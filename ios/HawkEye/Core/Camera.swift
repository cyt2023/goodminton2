import Foundation

/// Pinhole intrinsics in pixels of a `width` x `height` frame. On the iPhone they come from
/// the camera itself (per-frame intrinsic matrix), so no checkerboard calibration is needed.
struct Intrinsics: Codable, Equatable {
    var fx: Double, fy: Double, cx: Double, cy: Double
    var width: Double, height: Double
    /// "frame": the camera's per-frame matrix; "fov": estimated from the format's field of view.
    var source: String

    /// Same camera described in pixels of another frame size (e.g. a downscaled image).
    func scaled(toWidth w: Double, height h: Double) -> Intrinsics {
        let sx = w / width, sy = h / height
        return Intrinsics(fx: fx * sx, fy: fy * sy, cx: cx * sx, cy: cy * sy, width: w, height: h, source: source)
    }

    /// Horizontal field of view in degrees.
    var hfov: Double { 2 * atan(width / 2 / fx) * 180 / .pi }
}

/// Where the camera stands, from the court calibration (extrinsics) and the intrinsics.
struct CameraPose: Codable, Equatable {
    /// Camera centre in court metres: x across, y along (near baseline y = 0), z = height.
    var x: Double, y: Double, z: Double
    /// How well the calibration agrees with a real camera with these intrinsics: the court's
    /// x and y axes must come out perpendicular and equally scaled. Off by a lot means
    /// mis-clicked points (or wrong intrinsics).
    var axisAngleError: Double      // degrees away from 90
    var scaleError: Double          // |ratio of axis scales - 1|

    /// Thresholds from simulated calibrations (tools/cli-camera): correct clicks with 1.5 px
    /// noise stay well inside them, one point clicked on the wrong intersection does not.
    var consistent: Bool { axisAngleError < 1.5 && scaleError < 0.02 && z > 0 }

    func distance(to o: CameraPose) -> Double {
        ((x - o.x) * (x - o.x) + (y - o.y) * (y - o.y) + (z - o.z) * (z - o.z)).squareRoot()
    }

    /// Into the other end's court coordinates (two phones: B's court rotated 180 degrees).
    var rotated: CameraPose { CameraPose(x: Court.width - x, y: Court.length - y, z: z, axisAngleError: axisAngleError, scaleError: scaleError) }
}

enum CameraModel {
    /// Camera pose from a court -> image homography (pixels of the intrinsics' frame).
    static func pose(courtToImage H: Mat3, _ K: Intrinsics) -> CameraPose? {
        let m = H.m
        // A = K^-1 H
        func col(_ j: Int) -> [Double] {
            let u = m[j], v = m[3 + j], w = m[6 + j]
            return [(u - K.cx * w) / K.fx, (v - K.cy * w) / K.fy, w]
        }
        func dot(_ a: [Double], _ b: [Double]) -> Double { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
        func unit(_ a: [Double]) -> [Double] { let n = dot(a, a).squareRoot(); return a.map { $0 / n } }
        var m1 = col(0), m2 = col(1), m3 = col(2)
        let n1 = dot(m1, m1).squareRoot(), n2 = dot(m2, m2).squareRoot()
        guard n1 > 0, n2 > 0, n1.isFinite, n2.isFinite else { return nil }
        let cosA = dot(m1, m2) / (n1 * n2)
        // Court centre in front of the camera (positive depth).
        let lam = (n1 + n2) / 2
        if (m1[2] * Court.width / 2 + m2[2] * Court.length / 2 + m3[2]) / lam < 0 {
            m1 = m1.map { -$0 }; m2 = m2.map { -$0 }; m3 = m3.map { -$0 }
        }
        // Nearest rotation to the two measured axes (symmetric orthonormalisation).
        let a = unit(m1), b = unit(m2)
        let s = unit(zip(a, b).map { $0 + $1 }), d = unit(zip(a, b).map { $0 - $1 })
        let r1 = zip(s, d).map { ($0 + $1) / 2.squareRoot() }, r2 = zip(s, d).map { ($0 - $1) / 2.squareRoot() }
        let r3 = [r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]]
        let t = m3.map { $0 / lam }
        // C = -R^T t; world z = x across cross y along = up, so a real camera has z > 0
        // (z < 0 means the calibration is mirrored, e.g. left and right swapped).
        return CameraPose(x: -dot(r1, t), y: -dot(r2, t), z: -dot(r3, t),
                          axisAngleError: abs(90 - acos(max(-1, min(1, cosA))) * 180 / .pi),
                          scaleError: abs(n1 / n2 - 1))
    }

    static func pose(_ cal: Calibration, _ K: Intrinsics) -> CameraPose? { pose(courtToImage: cal.Hinv, K) }
}
