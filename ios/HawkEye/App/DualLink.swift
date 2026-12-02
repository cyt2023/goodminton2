import Foundation
import MultipeerConnectivity
import QuartzCore
import UIKit

enum DuoRole: String, CaseIterable {
    case solo, host, guest
    var cn: String { ["solo": "单机", "host": "A 端", "guest": "B 端"][rawValue]! }
}

/// Messages between the two phones (JSON over Multipeer Connectivity).
struct DuoMessage: Codable {
    enum Kind: String, Codable { case ping, pong, status, start, stop, landing }
    var kind: Kind
    var t0: Double? = nil, t1: Double? = nil          // clock sync
    var calibrated: Bool? = nil, rms: Double? = nil   // status
    var camera: CameraPose? = nil                      // status: sender's camera, in the RECEIVER's court coordinates
    var mode: Mode? = nil                              // start
    var landing: Landing? = nil                        // in the HOST's court coordinates
    var time: Double? = nil                            // contact time, HOST clock
    var snapshot: Data? = nil                          // JPEG of the guest's contact frame
    var zoom: Data? = nil                              // JPEG full-resolution crop around the shuttle
}

/// A phone nearby that has two-phone mode open.
struct DuoPeer: Identifiable, Equatable {
    var id: String                 // random per app launch, from the Bonjour discovery info
    var name: String               // "<device name> · <code>" (iOS shows most devices as just "iPhone")
    var mcID: MCPeerID
    var iSelected = false          // I tapped this phone
    var theySelected = false       // it tapped me (its invitation is waiting)
    /// Model name plus a short code, so two phones with the same name can be told apart.
    var label: String { name }
    static func code(_ id: String) -> String { String(id.prefix(4)).uppercased() }
}

/// Pairs two phones on the same Wi-Fi (or directly over peer-to-peer Wi-Fi / Bluetooth).
/// Every phone in two-phone mode both advertises and browses, so each sees a list of the
/// others. Pairing needs both sides to tap each other, in either order. Only the phone with
/// the smaller id sends the Multipeer invitation (two crossing invitations break each other);
/// the other phone announces its choice in its Bonjour info, and accepts the invitation once
/// it has chosen too. The phone with the smaller id becomes A (host).
/// After connecting, B measures the offset between the two clocks with ping/pong messages
/// (minimum round trip of 15). Camera timestamps use the same clock as CACurrentMediaTime(),
/// so B can convert its landing times to A's clock.
final class DualLink: NSObject, ObservableObject, MCSessionDelegate, MCNearbyServiceAdvertiserDelegate, MCNearbyServiceBrowserDelegate {
    static let service = "hawkeye-duo"
    @Published private(set) var role: DuoRole = .solo
    @Published private(set) var searching = false
    @Published private(set) var peers: [DuoPeer] = []
    @Published private(set) var connected = false
    @Published private(set) var peerName: String?
    @Published var peerCalibrated = false
    @Published var peerRMS: Double?
    @Published var peerCamera: CameraPose?
    @Published private(set) var clockOffset: Double?   // host clock minus this phone's clock (guest)
    @Published private(set) var roundTrip: Double?
    var onMessage: ((DuoMessage) -> Void)?

    /// This phone's id for this launch; the first 4 characters are shown as its code.
    let myID: String
    var myCode: String { DuoPeer.code(myID) }
    /// Bonjour instance name: iOS reports most phones as just "iPhone", and two phones
    /// advertising the same name collide, so the code is part of it.
    private let me: MCPeerID
    private var session: MCSession?
    private var advertiser: MCNearbyServiceAdvertiser?
    private var browser: MCNearbyServiceBrowser?
    private var pendingInvites: [String: (Bool, MCSession?) -> Void] = [:]
    private var pings = 0
    /// Debug: pair with the first phone found (two simulators, no tapping).
    private var autoSelect = false

    init(id: String = UUID().uuidString.replacingOccurrences(of: "-", with: ""), autoSelect: Bool = false) {
        myID = id
        me = MCPeerID(displayName: "\(UIDevice.current.name) · \(DuoPeer.code(id))")
        self.autoSelect = autoSelect
    }

    static func now() -> Double { CACurrentMediaTime() }

    /// Two-phone mode on: show up for others and list them.
    func startPairing() {
        stop()
        let s = MCSession(peer: me, securityIdentity: nil, encryptionPreference: .required)
        s.delegate = self
        session = s
        advertise(wants: nil)
        let b = MCNearbyServiceBrowser(peer: me, serviceType: Self.service)
        b.delegate = self; b.startBrowsingForPeers(); browser = b
        searching = true
    }

    /// Bonjour info: my id, and the phone I chose (so it can show "wants to pair").
    private func advertise(wants: String?) {
        advertiser?.stopAdvertisingPeer()
        var info = ["id": myID]
        if let wants { info["wants"] = wants }
        let a = MCNearbyServiceAdvertiser(peer: me, discoveryInfo: info, serviceType: Self.service)
        a.delegate = self; a.startAdvertisingPeer(); advertiser = a
    }

    /// Tap on a phone in the list.
    func select(_ p: DuoPeer) {
        guard let i = peers.firstIndex(where: { $0.id == p.id }), let s = session, !connected else { return }
        for j in peers.indices where j != i { peers[j].iSelected = false }
        peers[i].iSelected = true
        if let accept = pendingInvites.removeValue(forKey: p.id) {
            accept(true, s)                       // it already invited me
        } else if myID < p.id {
            browser?.invitePeer(p.mcID, to: s, withContext: Data(myID.utf8), timeout: 30)
        } else {
            advertise(wants: p.id)                // it invites me once it sees this, or when it is tapped
        }
    }

    /// Drop the partner and go back to the list.
    func unpair() { startPairing() }

    func stop() {
        advertiser?.stopAdvertisingPeer(); advertiser = nil
        browser?.stopBrowsingForPeers(); browser = nil
        session?.disconnect(); session = nil
        pendingInvites.values.forEach { $0(false, nil) }; pendingInvites = [:]
        peers = []; searching = false
        connected = false; peerName = nil; peerCalibrated = false; peerRMS = nil; peerCamera = nil; clockOffset = nil; roundTrip = nil
        role = .solo
    }

    func send(_ m: DuoMessage) {
        guard let s = session, !s.connectedPeers.isEmpty, let data = try? JSONEncoder().encode(m) else { return }
        try? s.send(data, toPeers: s.connectedPeers, with: .reliable)
    }

    /// Guest -> host clock.
    func toHostClock(_ t: Double) -> Double { role == .guest ? t + (clockOffset ?? 0) : t }

    private func syncClock() {
        pings = 0
        for i in 0..<15 {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1 * Double(i)) { [weak self] in
                self?.send(DuoMessage(kind: .ping, t0: Self.now()))
            }
        }
    }

    // MARK: delegates (called on Multipeer's queues; state is published on main)

    func advertiser(_ advertiser: MCNearbyServiceAdvertiser, didReceiveInvitationFromPeer peerID: MCPeerID, withContext context: Data?,
                    invitationHandler: @escaping (Bool, MCSession?) -> Void) {
        let theirID = context.flatMap { String(data: $0, encoding: .utf8) } ?? ""
        DispatchQueue.main.async { [self] in
            guard let s = session, !connected, !theirID.isEmpty else { invitationHandler(false, nil); return }
            if let i = peers.firstIndex(where: { $0.id == theirID }) { peers[i].theySelected = true }
            else { peers.append(DuoPeer(id: theirID, name: peerID.displayName, mcID: peerID, theySelected: true)) }
            if peers.first(where: { $0.id == theirID })?.iSelected == true {
                invitationHandler(true, s)        // both have chosen
            } else {
                pendingInvites[theirID]?(false, nil)
                pendingInvites[theirID] = invitationHandler
                if autoSelect, let p = peers.first(where: { $0.id == theirID }) { select(p) }
            }
        }
    }

    func browser(_ browser: MCNearbyServiceBrowser, foundPeer peerID: MCPeerID, withDiscoveryInfo info: [String: String]?) {
        guard let id = info?["id"], id != myID else { return }
        DispatchQueue.main.async { [self] in
            let wantsMe = info?["wants"] == myID
            if let i = peers.firstIndex(where: { $0.id == id }) {
                peers[i].mcID = peerID; peers[i].name = peerID.displayName
                if myID < id { peers[i].theySelected = wantsMe }
            } else {
                peers.append(DuoPeer(id: id, name: peerID.displayName, mcID: peerID, theySelected: myID < id && wantsMe))
            }
            guard let p = peers.first(where: { $0.id == id }) else { return }
            if autoSelect && !p.iSelected { select(p) }
        }
    }
    func browser(_ browser: MCNearbyServiceBrowser, lostPeer peerID: MCPeerID) {
        DispatchQueue.main.async { [self] in
            guard !connected else { return }
            for p in peers where p.mcID == peerID { pendingInvites.removeValue(forKey: p.id)?(false, nil) }
            peers.removeAll { $0.mcID == peerID }
        }
    }

    func session(_ session: MCSession, peer peerID: MCPeerID, didChange state: MCSessionState) {
        DispatchQueue.main.async { [self] in
            guard session === self.session else { return }
            let partner = peers.first { $0.mcID == peerID }
            switch state {
            case .connected:
                connected = true
                peerName = partner?.label ?? peerID.displayName
                role = myID < (partner?.id ?? "") ? .host : .guest
                // Paired: stop showing up for others.
                advertiser?.stopAdvertisingPeer(); browser?.stopBrowsingForPeers()
                searching = false
                pendingInvites.values.forEach { $0(false, nil) }; pendingInvites = [:]
                if role == .guest { syncClock() }
            case .notConnected:
                if connected {
                    // A declined duplicate request also reports notConnected; only a real
                    // loss of the partner sends this phone back to the list.
                    if session.connectedPeers.isEmpty { startPairing() }
                } else if let p = peers.first(where: { $0.mcID == peerID }), p.iSelected, myID < p.id, let s = self.session {
                    // My invitation lapsed (the other phone has not chosen yet): keep it open.
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1) { [weak self] in
                        guard let self, !self.connected, self.session === s, self.peers.first(where: { $0.id == p.id })?.iSelected == true else { return }
                        self.browser?.invitePeer(p.mcID, to: s, withContext: Data(self.myID.utf8), timeout: 30)
                    }
                }
            default: break
            }
        }
    }

    func session(_ session: MCSession, didReceive data: Data, fromPeer peerID: MCPeerID) {
        let t = Self.now()
        guard let m = try? JSONDecoder().decode(DuoMessage.self, from: data) else { return }
        switch m.kind {
        case .ping:
            send(DuoMessage(kind: .pong, t0: m.t0, t1: t))
        case .pong:
            guard let t0 = m.t0, let t1 = m.t1 else { return }
            let rtt = t - t0, off = t1 - (t0 + t) / 2
            DispatchQueue.main.async { [self] in
                if roundTrip == nil || rtt < roundTrip! { roundTrip = rtt; clockOffset = off }
            }
        case .status:
            DispatchQueue.main.async { [self] in peerCalibrated = m.calibrated ?? false; peerRMS = m.rms; peerCamera = m.camera }
        default:
            DispatchQueue.main.async { [self] in onMessage?(m) }
        }
    }

    func session(_ session: MCSession, didReceive stream: InputStream, withName streamName: String, fromPeer peerID: MCPeerID) {}
    func session(_ session: MCSession, didStartReceivingResourceWithName resourceName: String, fromPeer peerID: MCPeerID, with progress: Progress) {}
    func session(_ session: MCSession, didFinishReceivingResourceWithName resourceName: String, fromPeer peerID: MCPeerID, at localURL: URL?, withError error: Error?) {}
}
