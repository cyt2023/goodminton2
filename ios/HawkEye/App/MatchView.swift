import AVFoundation
import SwiftUI
import UIKit

/// Camera preview with the court boundary and the live shuttle position drawn on top.
struct LivePreview: UIViewRepresentable {
    let session: AVCaptureSession
    let calibration: Calibration?
    let mode: Mode
    let frameSize: CGSize
    let shuttle: Pt?
    var onTap: (CGPoint) -> Void

    final class V: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        let court = CAShapeLayer(), dot = CAShapeLayer()
        var draw: (() -> Void)?
        var onTap: ((CGPoint) -> Void)?
        override func layoutSubviews() { super.layoutSubviews(); court.frame = bounds; dot.frame = bounds; draw?() }
        @objc func tapped(_ g: UITapGestureRecognizer) { onTap?(preview.captureDevicePointConverted(fromLayerPoint: g.location(in: self))) }
    }

    func makeUIView(context: Context) -> V {
        let v = V()
        v.backgroundColor = .black
        v.preview.session = session
        v.preview.videoGravity = .resizeAspect
        if let c = v.preview.connection, c.isVideoRotationAngleSupported(0) { c.videoRotationAngle = 0 }
        v.court.strokeColor = UIColor.systemYellow.cgColor; v.court.fillColor = nil; v.court.lineWidth = 1.5
        v.dot.fillColor = UIColor.systemOrange.cgColor
        v.layer.addSublayer(v.court); v.layer.addSublayer(v.dot)
        v.addGestureRecognizer(UITapGestureRecognizer(target: v, action: #selector(V.tapped(_:))))
        return v
    }

    func updateUIView(_ v: V, context: Context) {
        v.onTap = onTap
        if let c = v.preview.connection, c.isVideoRotationAngleSupported(0) { c.videoRotationAngle = 0 }
        let cal = calibration, mode = self.mode, size = frameSize, shuttle = self.shuttle
        v.draw = { [weak v] in
            guard let v, size.width > 0 else { return }
            func layerPt(_ px: Pt) -> CGPoint {
                v.preview.layerPointConverted(fromCaptureDevicePoint: CGPoint(x: px.x / size.width, y: px.y / size.height))
            }
            let path = UIBezierPath()
            if let cal {
                let b = Court.boundary(mode)
                let corners = [Pt(b.x0, b.y0), Pt(b.x1, b.y0), Pt(b.x1, b.y1), Pt(b.x0, b.y1), Pt(b.x0, b.y0)]
                for i in 0..<4 {
                    var started = false
                    for k in 0...40 {
                        guard let px = cal.toImage(corners[i] + (corners[i + 1] - corners[i]) * (Double(k) / 40)) else { started = false; continue }
                        if started { path.addLine(to: layerPt(px)) } else { path.move(to: layerPt(px)); started = true }
                    }
                }
            }
            v.court.path = path.cgPath
            if let s = shuttle { let p = layerPt(s); v.dot.path = UIBezierPath(ovalIn: CGRect(x: p.x - 5, y: p.y - 5, width: 10, height: 10)).cgPath }
            else { v.dot.path = nil }
        }
        v.draw?()
    }
}

/// Live match: frame the court -> calibrate on a camera frame -> play; every landing is
/// called as it happens, and the replay button shows the last one (snapshot + 3D).
struct MatchView: View {
    @EnvironmentObject var store: Store
    var onFinish: (String?) -> Void
    @StateObject private var engine = MatchEngine()
    @StateObject private var link = MatchView.makeLink()
    @State private var duo = false
    private var role: DuoRole { duo ? link.role : .solo }
    @State private var quality: CaptureQuality = .uhd60
    @State private var mode: Mode = .singles
    @State private var calibrating = false
    @State private var calImage: UIImage?
    @State private var calPoints: [String: Pt] = [:]
    @State private var replayIndex: Int?
    @State private var error: String?

    var body: some View {
        ZStack {
            LivePreview(session: engine.session, calibration: engine.calibration, mode: mode, frameSize: engine.frameSize,
                        shuttle: engine.phase == .playing ? engine.shuttle : nil) { p in
                if engine.phase != .playing { engine.focus(at: p) }
            }
            .ignoresSafeArea()
            HStack(alignment: .top) {
                // Scrolls only when the setup steps no longer fit on the screen.
                ViewThatFits(in: .vertical) { panel.padding(12); ScrollView { panel.padding(12) } }
                    .frame(width: 250, alignment: .leading)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 14))
                    .foregroundStyle(.white).tint(.yellow)
                Spacer()
                if engine.phase == .playing || engine.phase == .finished { rightSide }
            }
            .padding(12)
        }
        .statusBarHidden()
        .fullScreenCover(isPresented: $calibrating) {
            NavigationStack {
                CalibrationEditor(image: calImage, points: $calPoints, saveTitle: "用这个标定", extra: {
                    Picker("比赛", selection: $mode) { ForEach(Mode.allCases, id: \.self) { Text($0.cn).tag($0) } }.pickerStyle(.segmented)
                }, onSave: {
                    engine.mode = mode
                    engine.setCalibration(calPoints)
                    calibrating = false
                })
                .navigationTitle("标定场地（点场地线交点）")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { ToolbarItem(placement: .cancellationAction) { Button("取消") { calibrating = false } } }
            }
        }
        .fullScreenCover(isPresented: Binding(get: { replayIndex != nil }, set: { if !$0 { replayIndex = nil } })) {
            if let i = replayIndex, !engine.landings.isEmpty {
                ReplayView(folder: engine.sessionID.flatMap { id in store.sessions.first { $0.id == id } }.map { store.folder($0) },
                           landings: engine.landings, mode: engine.mode, index: min(i, engine.landings.count - 1))
            }
        }
        .alert("出错了", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) { Button("好") {} } message: { Text(error ?? "") }
        .onAppear(perform: setup)
        .onDisappear { engine.shutdown(); link.stop() }
        .onChange(of: engine.landings.count) { _, n in debugAutoReplay(n) }
        .onChange(of: link.connected) { _, on in if on { engine.sendStatus() } }
        // Here rather than inside the panel: the panel exists twice (fitting / scrolling).
        .onChange(of: quality) { _, v in engine.configure(v, store: store) }
        .onChange(of: duo) { _, on in
            if on { link.startPairing() } else { link.stop() }
            engine.link = on ? link : nil
        }
    }

    @ViewBuilder private var panel: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Button { finishAndLeave() } label: { Image(systemName: "xmark.circle.fill").font(.title2) }
                    .disabled(engine.phase == .finishing)
                Text("实时比赛").font(.headline)
            }
            switch engine.phase {
            case .setup, .ready:
                Picker("模式", selection: $duo) { Text("单机").tag(false); Text("双机").tag(true) }
                    .pickerStyle(.segmented)
                if duo && !link.connected {
                    pairing
                } else {
                if duo { duoStatus }
                Text(role == .solo ? "1 手机横放在三脚架上，斜对着要判的线，整块场地尽量都在画面里。点画面对焦。"
                                   : "1 两部手机各放在一端底线后面的中间，三脚架尽量高，整块场地都在画面里。点画面对焦。").font(.caption)
                Picker("画质", selection: $quality) { ForEach(engine.supportedQualities) { Text($0.label).tag($0) } }
                    .pickerStyle(.segmented)
                if quality == .uhd120 { Text("4K 120 很占空间（约 1 GB/分钟），实时处理也可能跟不上。").font(.caption2).foregroundStyle(.orange) }
                if let k = engine.intrinsics {
                    Label(String(format: "内参已自动获取：焦距 %.0f px · 水平视角 %.0f°%@", k.fx, k.hfov, k.source == "fov" ? "（按镜头视角估算）" : ""),
                          systemImage: "camera.metering.center.weighted").font(.caption2).foregroundStyle(.green).fixedSize(horizontal: false, vertical: true)
                } else {
                    Text("正在读取相机内参…").font(.caption2).foregroundStyle(.secondary)
                }
                Toggle("锁定曝光/对焦", isOn: Binding(get: { engine.locked }, set: { engine.setLocked($0) }))
                Toggle("快门 1/1000", isOn: Binding(get: { engine.fastShutter }, set: { engine.setFastShutter($0) }))
                Text("2 在画面上点场地线交点（先点几个角）。").font(.caption)
                Button(engine.calibration == nil ? "标定场地" : "重新标定") {
                    calImage = engine.snapshot()
                    calPoints = engine.points
                    calibrating = calImage != nil
                    if calImage == nil { error = "还没有相机画面" }
                }
                .buttonStyle(.bordered)
                if let cal = engine.calibration {
                    Text(String(format: "已标定 %d 点，误差 %.1f px · %@", cal.nPoints, cal.residualRMS, engine.mode.cn)).font(.caption).foregroundStyle(.green)
                    if let p = engine.cameraPose { poseText(p) }
                    if role == .guest {
                        Text("3 两部都标定好后，任意一部点开始，两部一起录。开始后不要再碰手机。").font(.caption)
                        if !link.peerCalibrated { Text("等 A 端标定…").font(.caption2).foregroundStyle(.orange) }
                        Button("开始比赛") { link.send(DuoMessage(kind: .start)) }.buttonStyle(.borderedProminent).disabled(!link.peerCalibrated)
                    } else {
                        Text(role == .host ? "3 两部都标定好后，任意一部点开始，两部一起录。开始后不要再碰手机。" : "3 开始比赛后不要再碰手机。前 4 秒在建立背景。").font(.caption)
                        if role == .host && !link.peerCalibrated { Text("B 端还没标定，现在开始只用这一部手机。").font(.caption2).foregroundStyle(.orange) }
                        Button("开始比赛") { startMatch() }.buttonStyle(.borderedProminent)
                    }
                }
                }
                Text(engine.status).font(.caption2).foregroundStyle(.secondary)
            case .playing:
                Text(String(format: "%02d:%02d", Int(engine.elapsed) / 60, Int(engine.elapsed) % 60)).font(.title.monospacedDigit())
                if engine.warming { Label("建立背景中…", systemImage: "hourglass").font(.caption) }
                Text("落点 \(engine.landings.count) 个 · 界内 \(engine.landings.filter { $0.result.call == .IN }.count) · 出界 \(engine.landings.filter { $0.result.call == .OUT }.count)")
                    .font(.caption)
                if role != .solo { duoStatus }
                if engine.behindFrames > Int(engine.fps / 4) { Text("处理跟不上（落后 \(engine.behindFrames) 帧），可以换低一档画质").font(.caption2).foregroundStyle(.orange) }
                Button("结束比赛") { engine.stop() }.buttonStyle(.bordered).tint(.red)
            case .finishing:
                ProgressView("保存中…")
            case .finished:
                Text("比赛结束：\(engine.landings.count) 个落点，录像已保存。").font(.caption)
                Button("查看全部落点") { onFinish(engine.sessionID) }.buttonStyle(.borderedProminent)
            }
        }
    }

    /// Camera position from the calibration + intrinsics, and whether the two agree.
    @ViewBuilder private func poseText(_ p: CameraPose) -> some View {
        let behind = p.y < 0 ? String(format: "近端底线后 %.1f m", -p.y) : String(format: "近端底线前 %.1f m", p.y)
        Text(String(format: "相机高 %.2f m · %@ · 离中线 %.1f m", p.z, behind, p.x - Court.width / 2)).font(.caption2).fixedSize(horizontal: false, vertical: true)
        if !p.consistent {
            Text(String(format: "标定点和相机内参对不上（直角偏 %.1f°，比例差 %.0f%%），多半有点点错了，建议重新标定。", p.axisAngleError, p.scaleError * 100))
                .font(.caption2).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
        }
    }

    /// Two-phone mode before pairing: phones on the same Wi-Fi that have two-phone mode open.
    @ViewBuilder private var pairing: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("同一个 Wi-Fi 下打开“双机”的手机会出现在这里。两部手机互相点选对方，就配对成功。").font(.caption).fixedSize(horizontal: false, vertical: true)
            Text("本机编号 \(link.myCode)").font(.caption.bold())
            if link.peers.isEmpty {
                HStack(spacing: 6) { ProgressView(); Text("正在找附近的手机…").font(.caption2) }
            }
            ForEach(link.peers) { p in
                Button { link.select(p) } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Label(p.label, systemImage: p.iSelected ? "checkmark.circle.fill" : "iphone").font(.callout)
                        if p.theySelected && !p.iSelected { Text("想和你配对，点一下确认").font(.caption2).foregroundStyle(.yellow) }
                        else if p.iSelected { Text("已选择，等对方也选你…").font(.caption2).foregroundStyle(.secondary) }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .buttonStyle(.bordered)
            }
        }
    }

    @ViewBuilder private var duoStatus: some View {
        VStack(alignment: .leading, spacing: 2) {
            if link.connected {
                HStack {
                    Label("已配对：\(link.peerName ?? "") · 本机是 \(link.role.cn)", systemImage: "link").font(.caption).foregroundStyle(.green)
                    if engine.phase == .setup || engine.phase == .ready { Button("取消") { link.unpair() }.font(.caption2) }
                }
                if role == .guest, let rtt = link.roundTrip { Text(String(format: "时钟已对齐（误差 < %.0f ms）", max(1, (rtt * 500).rounded(.up)))).font(.caption2) }
                if role == .host { Text(link.peerCalibrated ? String(format: "B 端已标定（误差 %.1f px）", link.peerRMS ?? 0) : "B 端还没标定").font(.caption2) }
                if let mine = engine.cameraPose, let other = link.peerCamera {
                    Text(String(format: "两部手机相距 %.2f m（由两边的标定算出）", mine.distance(to: other))).font(.caption2).fixedSize(horizontal: false, vertical: true)
                }
            } else {
                Label(role == .host ? "等待 B 端连接…" : "正在找 A 端…", systemImage: "antenna.radiowaves.left.and.right").font(.caption).foregroundStyle(.orange)
            }
        }
    }

    @ViewBuilder private var rightSide: some View {
        VStack(alignment: .trailing, spacing: 10) {
            if let b = engine.banner {
                VStack(alignment: .trailing, spacing: 2) {
                    Text(b.result.call.cn).font(.system(size: 30, weight: .heavy))
                    Text(String(format: "%.1f s · P(界内) %.2f", b.candidate.contactTime, b.result.pIn)).font(.caption)
                }
                .padding(.horizontal, 14).padding(.vertical, 8)
                .background(b.result.call.color.opacity(0.9), in: RoundedRectangle(cornerRadius: 12))
                .foregroundStyle(.white)
            }
            Button { replayIndex = engine.landings.count - 1 } label: {
                Label("回放", systemImage: "play.rectangle.fill").font(.title3.bold()).padding(.horizontal, 10).padding(.vertical, 6)
            }
            .buttonStyle(.borderedProminent)
            .disabled(engine.landings.isEmpty)
        }
    }

    /// Debug builds: HAWKEYE_DUO_ROLE=host|guest fixes the id (host gets the smaller one) and
    /// pairs with the first phone found, for two-simulator tests without tapping.
    static func makeLink() -> DualLink {
        #if DEBUG
        if let r = ProcessInfo.processInfo.environment["HAWKEYE_DUO_ROLE"] {
            return DualLink(id: r == "host" ? "0000host" : "1111guest", autoSelect: true)
        }
        #endif
        return DualLink()
    }

    private func setup() {
        link.onMessage = { m in engine.receive(m) }
        AVCaptureDevice.requestAccess(for: .video) { ok in
            DispatchQueue.main.async {
                if ok || ProcessInfo.processInfo.environment["HAWKEYE_LIVE_FILE"] != nil { engine.configure(quality, store: store) }
                else { error = "没有相机权限：设置 › 隐私 › 相机" }
                debugPreset()
            }
        }
    }

    private func startMatch() {
        do { try engine.start() } catch { self.error = "无法开始：\(error.localizedDescription)" }
    }

    private func finishAndLeave() {
        if engine.phase == .playing {
            engine.stop()
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { onFinish(engine.sessionID) }
        } else {
            onFinish(engine.phase == .finished ? engine.sessionID : nil)
        }
    }

    // Debug builds only: HAWKEYE_LIVE_CAL=<calibration.json> presets the calibration,
    // HAWKEYE_LIVE_AUTOSTART=1 starts the match, HAWKEYE_LIVE_AUTOREPLAY=1 opens the
    // replay at the first landing (simulator tests without tapping).
    private func debugPreset() {
        #if DEBUG
        let env = ProcessInfo.processInfo.environment
        if let f = env["HAWKEYE_LIVE_CAL"], let d = try? Data(contentsOf: URL(fileURLWithPath: f)),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let cp = j["court_points"] as? [String: [Double]] {
            if env["HAWKEYE_DUO_ROLE"] != nil { duo = true }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                engine.setCalibration(cp.mapValues { Pt($0[0], $0[1]) })
                guard env["HAWKEYE_LIVE_AUTOSTART"] != nil else { return }
                // Two phones: wait until paired; the host then waits (up to 30 s) for B's calibration.
                func tryStart(_ n: Int) {
                    if duo && !link.connected && n < 60 { DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { tryStart(n + 1) }; return }
                    if role == .guest { return }
                    if role != .host || link.peerCalibrated || n > 120 { startMatch() }
                    else { DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { tryStart(n + 1) } }
                }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { tryStart(0) }
            }
        }
        #endif
    }

    private func debugAutoReplay(_ n: Int) {
        #if DEBUG
        if n == 1, ProcessInfo.processInfo.environment["HAWKEYE_LIVE_AUTOREPLAY"] != nil { replayIndex = 0 }
        #endif
    }
}
