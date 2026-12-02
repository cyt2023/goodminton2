// Simulated calibrations: checks CameraModel.pose (camera position from court calibration +
// intrinsics) and sets the consistency thresholds in CameraPose.consistent.
//   swiftc -O -o /tmp/hawkeye-camera HawkEye/Core/*.swift tools/cli-camera/main.swift && /tmp/hawkeye-camera
import Foundation

let W = 3840.0, Hh = 2160.0
let K = Intrinsics(fx: 2750, fy: 2750, cx: W / 2, cy: Hh / 2, width: W, height: Hh, source: "sim")   // ~70 deg, iPhone 1x in 4K

/// Camera at C (court m, z up) looking at target; returns a court point -> pixel function.
func camera(_ C: [Double], look T: [Double]) -> ([Double]) -> Pt? {
    func unit(_ a: [Double]) -> [Double] { let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).squareRoot(); return a.map { $0 / n } }
    func cross(_ a: [Double], _ b: [Double]) -> [Double] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
    let z = unit(zip(T, C).map { $0 - $1 }), x = unit(cross(z, [0, 0, 1])), y = cross(z, x)
    return { P in
        let d = zip(P, C).map { $0 - $1 }
        let cx = d[0] * x[0] + d[1] * x[1] + d[2] * x[2], cy = d[0] * y[0] + d[1] * y[1] + d[2] * y[2], cz = d[0] * z[0] + d[1] * z[1] + d[2] * z[2]
        guard cz > 0.5 else { return nil }
        let p = Pt(K.fx * cx / cz + K.cx, K.fy * cy / cz + K.cy)
        return p.x >= 0 && p.y >= 0 && p.x < W && p.y < Hh ? p : nil
    }
}

var rng = Rng(seed: 7)
let setups: [(String, [Double])] = [
    ("behind baseline, 1.5 m high, 2 m back", [3.05, -2, 1.5]),
    ("behind baseline, 2.5 m high, 4 m back", [3.05, -4, 2.5]),
    ("behind baseline, off-centre", [1.0, -3, 1.8]),
    ("oblique, beside the court", [-2.5, -2.5, 1.8]),
]
let names = ["back_near/doubles_left", "back_near/doubles_right", "back_far/doubles_right", "back_far/doubles_left",
             "short_service_near/doubles_left", "short_service_near/doubles_right", "long_service_near/centre", "short_service_far/centre"]
for (label, C) in setups {
    let proj = camera(C, look: [3.05, 7.5, 0])
    var ang: [Double] = [], sc: [Double] = [], pos: [Double] = [], badAng: [Double] = [], badSc: [Double] = [], ok = 0, badCaught = 0
    let trials = 300
    for _ in 0..<trials {
        var pts: [String: Pt] = [:]
        for n in names { if let p = proj([Court.keypointByName[n]!.x, Court.keypointByName[n]!.y, 0]) { pts[n] = Pt(p.x + rng.normal() * 1.5, p.y + rng.normal() * 1.5) } }
        guard let cal = Calibration(points: pts, nSamples: 2), let p = CameraModel.pose(cal, K) else { continue }
        ang.append(p.axisAngleError); sc.append(p.scaleError)
        pos.append(((p.x - C[0]) * (p.x - C[0]) + (p.y - C[1]) * (p.y - C[1]) + (p.z - C[2]) * (p.z - C[2])).squareRoot())
        if p.consistent { ok += 1 }
        // One point clicked on the neighbouring intersection (e.g. the singles line instead of doubles).
        var bad = pts
        let cands = names.filter { bad[$0] != nil && $0.hasSuffix("doubles_right") }
        let k = cands[Int(rng.uniform() * Double(cands.count)) % cands.count]
        let wrong = k.replacingOccurrences(of: "doubles_right", with: "singles_right")
        if let q = proj([Court.keypointByName[wrong]!.x, Court.keypointByName[wrong]!.y, 0]) { bad[k] = q }
        if let cb = Calibration(points: bad, nSamples: 2), let pb = CameraModel.pose(cb, K) {
            badAng.append(pb.axisAngleError); badSc.append(pb.scaleError); if !pb.consistent { badCaught += 1 }
        }
    }
    func q(_ v: [Double], _ f: Double) -> Double { let s = v.sorted(); return s[min(s.count - 1, Int(Double(s.count) * f))] }
    print(label, "(\(names.filter { proj([Court.keypointByName[$0]!.x, Court.keypointByName[$0]!.y, 0]) != nil }.count) points visible)")
    print(String(format: "  correct clicks: angle err median %.2f / 99%% %.2f deg, scale err median %.3f / 99%% %.3f, position err median %.2f m / 95%% %.2f m, passes %d/%d",
                 q(ang, 0.5), q(ang, 0.99), q(sc, 0.5), q(sc, 0.99), q(pos, 0.5), q(pos, 0.95), ok, ang.count))
    print(String(format: "  one wrong point: angle err median %.2f deg, scale err median %.3f, flagged %d/%d", q(badAng, 0.5), q(badSc, 0.5), badCaught, badAng.count))
}
