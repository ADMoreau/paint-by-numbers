package io.github.admoreau.paintbynumbers.align

import android.graphics.Bitmap
import io.github.admoreau.paintbynumbers.tracking.M3
import io.github.admoreau.paintbynumbers.tracking.solveLinear
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.util.stream.Collectors
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * The plan's after-layer picture as the painted snap sees it: in grey, with a mask of where paint
 * should be by now (thin lines dropped, gaps closed, plus a margin of bare canvas round it).
 * [background] is the canvas colour (0xRRGGBB). Ported from `prototypes/sketch_align/salign/painted.py`.
 */
class PaintedModel(rgb: Mat, background: Int, diff: Int = 30) {
    val width: Int = rgb.cols()
    val height: Int = rgb.rows()
    /** Grey picture, CV_32F. */
    val lum: Mat = Mat()
    /** Where to compare, CV_8U 0/1. */
    val mask: Mat
    val paintedShare: Double
    /** Painted area's box: x0, y0, x1, y1 (exclusive). */
    val bbox: IntArray

    val usable: Boolean get() = paintedShare >= 0.01

    init {
        val g = Mat()
        Imgproc.cvtColor(rgb, g, Imgproc.COLOR_RGB2GRAY)
        g.convertTo(lum, CvType.CV_32F)
        g.release()
        val n = width * height
        val px = ByteArray(n * 3).also { rgb.get(0, 0, it) }
        val br = (background shr 16) and 0xFF
        val bg = (background shr 8) and 0xFF
        val bb = background and 0xFF
        val p = ByteArray(n) { i ->
            val d = abs((px[3 * i].toInt() and 0xFF) - br) + abs((px[3 * i + 1].toInt() and 0xFF) - bg) + abs((px[3 * i + 2].toInt() and 0xFF) - bb)
            if (d > diff) 1 else 0
        }
        val L = max(width, height)
        val painted = Mat(height, width, CvType.CV_8UC1).also { it.put(0, 0, p) }
        Imgproc.morphologyEx(painted, painted, Imgproc.MORPH_OPEN, ellipse(odd(0.012 * L))) // thin lines aren't painted areas
        paintedShare = Core.sumElems(painted).`val`[0] / n
        val k = odd(0.06 * L)
        mask = Mat()
        Imgproc.morphologyEx(painted, mask, Imgproc.MORPH_CLOSE, ellipse(k))
        Imgproc.dilate(mask, mask, ellipse(odd((k / 2).toDouble()))) // plus a margin of bare canvas
        painted.release()
        val m = ByteArray(n).also { mask.get(0, 0, it) }
        var x0 = width; var y0 = height; var x1 = -1; var y1 = -1
        for (y in 0 until height) for (x in 0 until width) if (m[y * width + x].toInt() != 0) {
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y
        }
        bbox = if (x1 < 0) intArrayOf(0, 0, width, height) else intArrayOf(x0, y0, x1 + 1, y1 + 1)
    }

    fun release() { lum.release(); mask.release() }

    companion object {
        internal fun odd(v: Double): Int { val k = max(3, v.roundToInt()); return if (k % 2 == 1) k else k + 1 }
        private fun ellipse(k: Int) = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble()))

        fun fromBitmap(bitmap: Bitmap, background: Int): PaintedModel {
            val rgba = Mat()
            Utils.bitmapToMat(bitmap, rgba)
            val rgb = Mat()
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
            rgba.release()
            return PaintedModel(rgb, background).also { rgb.release() }
        }
    }
}

/**
 * Finds the image on a canvas that is already partly painted: "Snap to drawing" once the sketch is
 * covered. It matches light and dark areas of the painting so far against the plan's after-layer
 * picture: a search over every size and turn (normalised correlation on a 256-pixel copy), then a
 * robust Gauss-Newton fit of position, size and turn, then shear, then perspective. See
 * `prototypes/sketch_align/salign/painted.py`, which this follows step for step.
 *
 * Placements map picture pixels to frame pixels (row-major 3x3).
 */
object PaintedAligner {
    const val WORK_LONG = 256
    /** A start that refines to this correlation is taken without searching. */
    const val ACCEPT = 0.75
    /** Below this correlation the picture wasn't found. */
    const val FOUND = 0.5

    class Candidate(val score: Double, val H: DoubleArray)

    class Result(val H: DoubleArray, val ncc: Double, val coarse: Double, val millis: Map<String, Long> = emptyMap())

    private enum class Kind(val n: Int) { SIMILARITY(4), AFFINE(6), HOMOGRAPHY(8) }

    /** Coarse to fine: frame px between samples, blur in samples, what may change. */
    private val LEVELS = listOf(Triple(8.0, 3.0, Kind.SIMILARITY), Triple(8.0, 3.0, Kind.AFFINE), Triple(4.0, 2.0, Kind.AFFINE), Triple(4.0, 2.0, Kind.HOMOGRAPHY), Triple(2.0, 1.2, Kind.HOMOGRAPHY))

    private fun diag(a: Double, b: Double) = doubleArrayOf(a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, 1.0)
    private fun normalize(h: DoubleArray): DoubleArray = DoubleArray(9) { h[it] / h[8] }

    /** The frame scaled to [WORK_LONG] (CV_32F, blurred), and the scale. */
    private fun work(frame: Mat): Pair<Double, Mat> {
        val f = WORK_LONG.toDouble() / max(frame.cols(), frame.rows())
        val small = Mat()
        Imgproc.resize(frame, small, Size(), f, f, Imgproc.INTER_AREA)
        val fr = Mat()
        small.convertTo(fr, CvType.CV_32F)
        small.release()
        Imgproc.GaussianBlur(fr, fr, Size(), 1.0)
        return f to fr
    }

    /** Best spot for each size ([scales]: painted area's long side, work px) and turn ([angles], degrees as getRotationMatrix2D takes them). */
    fun search(model: PaintedModel, frame: Mat, angles: DoubleArray, scales: DoubleArray): List<Candidate> {
        val (f, fr) = work(frame)
        val (x0, y0, x1, y1) = model.bbox.toList()
        val lum = model.lum.submat(y0, y1, x0, x1)
        val mask = Mat().also { model.mask.submat(y0, y1, x0, x1).convertTo(it, CvType.CV_32F) }
        val crop = doubleArrayOf(1.0, 0.0, -x0.toDouble(), 0.0, 1.0, -y0.toDouble(), 0.0, 0.0, 1.0)
        val out = scales.toList().parallelStream().map { sc ->
            val found = ArrayList<Candidate>()
            val ff = sc / max(lum.cols(), lum.rows())
            val L = Mat()
            Imgproc.resize(lum, L, Size(), ff, ff, Imgproc.INTER_AREA)
            if (min(L.cols(), L.rows()) >= 8) {
                Imgproc.GaussianBlur(L, L, Size(), 1.0)
                val M = Mat()
                Imgproc.resize(mask, M, L.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
                val w = L.cols()
                val h = L.rows()
                val T = Mat()
                val Mk = Mat()
                val m = Mat()
                for (a in angles) {
                    val Rm = Imgproc.getRotationMatrix2D(Point(w / 2.0, h / 2.0), a, 1.0)
                    val R = DoubleArray(6).also { Rm.get(0, 0, it) }
                    val c = abs(R[0])
                    val s = abs(R[1])
                    val nw = (h * s + w * c).toInt() + 1
                    val nh = (h * c + w * s).toInt() + 1
                    if (nw >= fr.cols() || nh >= fr.rows()) { Rm.release(); continue }
                    R[2] += nw / 2.0 - w / 2.0
                    R[5] += nh / 2.0 - h / 2.0
                    Rm.put(0, 0, *R)
                    Imgproc.warpAffine(L, T, Rm, Size(nw.toDouble(), nh.toDouble()))
                    Imgproc.warpAffine(M, Mk, Rm, Size(nw.toDouble(), nh.toDouble()))
                    Rm.release()
                    Imgproc.threshold(Mk, Mk, 0.5, 1.0, Imgproc.THRESH_BINARY)
                    Imgproc.matchTemplate(fr, T, m, Imgproc.TM_CCOEFF_NORMED, Mk)
                    Core.patchNaNs(m, -1.0)
                    val mm = Core.minMaxLoc(m)
                    // picture px -> crop -> scaled -> turned -> placed (work px) -> frame px
                    val A = M3.mul(doubleArrayOf(R[0], R[1], R[2] + mm.maxLoc.x, R[3], R[4], R[5] + mm.maxLoc.y, 0.0, 0.0, 1.0), M3.mul(diag(ff, ff), crop))
                    found += Candidate(if (mm.maxVal.isFinite()) mm.maxVal else -1.0, M3.mul(diag(1 / f, 1 / f), A))
                }
                for (x in listOf(M, T, Mk, m)) x.release()
            }
            L.release()
            found
        }.collect(Collectors.toList()).flatten()
        mask.release()
        fr.release()
        return out.sortedByDescending { it.score }
    }

    private fun bilinear(img: FloatArray, w: Int, h: Int, x: Double, y: Double): Double {
        val xc = x.coerceIn(0.0, w - 1.001)
        val yc = y.coerceIn(0.0, h - 1.001)
        val x0 = xc.toInt()
        val y0 = yc.toInt()
        val fx = xc - x0
        val fy = yc - y0
        val i = y0 * w + x0
        return (img[i] * (1 - fx) + img[i + 1] * fx) * (1 - fy) + (img[i + w] * (1 - fx) + img[i + w + 1] * fx) * fy
    }

    private fun update(kind: Kind, d: DoubleArray): DoubleArray {
        val D = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        if (kind == Kind.SIMILARITY) {
            D[0] += d[0]; D[4] += d[0]; D[1] -= d[1]; D[3] += d[1]; D[2] += d[2]; D[5] += d[3]
        } else {
            D[0] += d[0]; D[1] += d[1]; D[2] += d[2]; D[3] += d[3]; D[4] += d[4]; D[5] += d[5]
            if (kind == Kind.HOMOGRAPHY) { D[6] += d[6]; D[7] += d[7] }
        }
        return D
    }

    private fun median(v: DoubleArray, n: Int): Double {
        val s = v.copyOf(n).also { it.sort() }
        return if (n % 2 == 1) s[n / 2] else 0.5 * (s[n / 2 - 1] + s[n / 2])
    }

    private fun floats(m: Mat): FloatArray = FloatArray((m.total() * m.channels()).toInt()).also { m.get(0, 0, it) }

    /**
     * Fits placement [H0] (picture px -> frame px) so frame(H x) ~ a * picture(x) + b over the mask
     * (robust Gauss-Newton with Levenberg-Marquardt damping). The update is composed on the picture
     * side in normalised coordinates, H <- H N^-1 (I + D) N. Returns the placement and the final
     * normalised correlation (-1 when too little of the picture is in view).
     */
    fun refine(model: PaintedModel, frame: Mat, H0: DoubleArray, iters: Int = 20, maxPoints: Int = 12000): Pair<DoubleArray, Double> {
        val Fw = frame.cols()
        val Fh = frame.rows()
        val frame32 = Mat().also { frame.convertTo(it, CvType.CV_32F) }
        val iw = model.width
        val ih = model.height
        val sN = max(iw, ih) / 2.0
        val N = doubleArrayOf(1 / sN, 0.0, -iw / 2.0 / sN, 0.0, 1 / sN, -ih / 2.0 / sN, 0.0, 0.0, 1.0)
        val Ni = M3.inv(N)!!
        var H = normalize(H0)
        var ncc = -1.0
        val T = Mat()
        val M = Mat()
        val fbM = Mat()
        val gxM = Mat()
        val gyM = Mat()
        try {
            for ((spacing, blur, kind0) in LEVELS) {
                var kind = kind0
                val s = sqrt(abs(H[0] * H[4] - H[1] * H[3])) // frame px per picture px
                val f = min(1.0, max(s / spacing, 32.0 / max(iw, ih))) // samples per picture px
                Imgproc.resize(model.lum, T, Size(), f, f, Imgproc.INTER_AREA)
                Imgproc.GaussianBlur(T, T, Size(), blur)
                Imgproc.resize(model.mask, M, T.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
                val tw = T.cols()
                val th = T.rows()
                val tA = floats(T)
                val mA = ByteArray(tw * th).also { M.get(0, 0, it) }
                // only samples that land in view now (with a margin): close up, most of the picture is outside
                val mx = 0.15 * Fw
                val my = 0.15 * Fh
                val idx = ArrayList<Int>()
                var total = 0
                for (y in 0 until th) for (x in 0 until tw) {
                    if (mA[y * tw + x].toInt() == 0) continue
                    total++
                    val X = (x + 0.5) / f - 0.5
                    val Y = (y + 0.5) / f - 0.5
                    val w0 = H[6] * X + H[7] * Y + H[8]
                    val u0 = (H[0] * X + H[1] * Y + H[2]) / w0
                    val v0 = (H[3] * X + H[4] * Y + H[5]) / w0
                    if (w0 > 0 && u0 > -mx && v0 > -my && u0 < Fw + mx && v0 < Fh + my) idx += y * tw + x
                }
                if (idx.size < 50) return H to -1.0
                if (kind == Kind.HOMOGRAPHY && idx.size < 0.5 * total) kind = Kind.AFFINE // under half in view: perspective is poorly pinned down, keep it
                val n = kind.n
                val step = max(1, idx.size / maxPoints)
                val cnt = (idx.size + step - 1) / step
                val X = DoubleArray(cnt); val Y = DoubleArray(cnt); val tv = DoubleArray(cnt)
                for (j in 0 until cnt) {
                    val p = idx[j * step]
                    val x = p % tw
                    val y = p / tw
                    X[j] = (x + 0.5) / f - 0.5; Y[j] = (y + 0.5) / f - 0.5; tv[j] = tA[p].toDouble()
                }
                val Xc = DoubleArray(cnt) { X[it] - iw / 2.0 }
                val Yc = DoubleArray(cnt) { Y[it] - ih / 2.0 }
                Imgproc.GaussianBlur(frame32, fbM, Size(), max(0.5, blur * s / f))
                Imgproc.Sobel(fbM, gxM, CvType.CV_32F, 1, 0, 3)
                Imgproc.Sobel(fbM, gyM, CvType.CV_32F, 0, 1, 3)
                val fb = floats(fbM)
                val gx = floats(gxM).also { for (i in it.indices) it[i] /= 8f }
                val gy = floats(gyM).also { for (i in it.indices) it[i] /= 8f }

                class Eval(val u: DoubleArray, val v: DoubleArray, val w: DoubleArray, val inside: BooleanArray, val F: DoubleArray, val res: DoubleArray)

                fun evaluate(H: DoubleArray): Eval? {
                    val u = DoubleArray(cnt); val v = DoubleArray(cnt); val w = DoubleArray(cnt); val F = DoubleArray(cnt)
                    val inside = BooleanArray(cnt)
                    var k = 0
                    var st = 0.0; var sf = 0.0; var stt = 0.0; var stf = 0.0
                    for (j in 0 until cnt) {
                        w[j] = H[6] * X[j] + H[7] * Y[j] + H[8]
                        u[j] = (H[0] * X[j] + H[1] * Y[j] + H[2]) / w[j]
                        v[j] = (H[3] * X[j] + H[4] * Y[j] + H[5]) / w[j]
                        inside[j] = w[j] > 0 && u[j] >= 1 && v[j] >= 1 && u[j] < Fw - 2 && v[j] < Fh - 2
                        F[j] = bilinear(fb, Fw, Fh, u[j], v[j])
                        if (inside[j]) { k++; st += tv[j]; sf += F[j]; stt += tv[j] * tv[j]; stf += tv[j] * F[j] }
                    }
                    if (k < 50) return null
                    // F ~ a t + b, least squares over the points in view
                    val det = k * stt - st * st
                    val a = if (det != 0.0) (k * stf - st * sf) / det else 0.0
                    val b = (sf - a * st) / k
                    return Eval(u, v, w, inside, F, DoubleArray(cnt) { F[it] - (a * tv[it] + b) })
                }

                fun cost(e: Eval, k: Double): Double {
                    var hub = 0.0
                    var out = 0
                    for (j in 0 until cnt) {
                        if (!e.inside[j]) { out++; continue }
                        val r = abs(e.res[j])
                        hub += if (r <= k) 0.5 * r * r else k * (r - 0.5 * k)
                    }
                    return (hub + out * 0.5 * k * k) / cnt // out of view: a flat penalty
                }

                var e = evaluate(H) ?: return H to -1.0
                val absIn = DoubleArray(cnt)
                var nIn = 0
                for (j in 0 until cnt) if (e.inside[j]) absIn[nIn++] = abs(e.res[j])
                val kH = 1.5 * (1.4826 * median(absIn, nIn) + 1e-6)
                var c0 = cost(e, kH)
                var lam = 1e-3
                val m = n + 2
                val J = DoubleArray(m)
                for (it in 0 until iters) {
                    val A = DoubleArray(m * m)
                    val g = DoubleArray(m)
                    for (j in 0 until cnt) {
                        if (!e.inside[j]) continue
                        val Gx = bilinear(gx, Fw, Fh, e.u[j], e.v[j])
                        val Gy = bilinear(gy, Fw, Fh, e.u[j], e.v[j])
                        // brightness change per picture-px move of the sample point (chain rule through H)
                        val gX = Gx * (H[0] - e.u[j] * H[6]) / e.w[j] + Gy * (H[3] - e.v[j] * H[6]) / e.w[j]
                        val gY = Gx * (H[1] - e.u[j] * H[7]) / e.w[j] + Gy * (H[4] - e.v[j] * H[7]) / e.w[j]
                        if (kind == Kind.SIMILARITY) {
                            J[0] = gX * Xc[j] + gY * Yc[j]; J[1] = -gX * Yc[j] + gY * Xc[j]; J[2] = gX * sN; J[3] = gY * sN
                        } else {
                            J[0] = gX * Xc[j]; J[1] = gX * Yc[j]; J[2] = gX * sN; J[3] = gY * Xc[j]; J[4] = gY * Yc[j]; J[5] = gY * sN
                            if (kind == Kind.HOMOGRAPHY) {
                                val p = gX * Xc[j] + gY * Yc[j]
                                J[6] = -p * Xc[j] / sN; J[7] = -p * Yc[j] / sN
                            }
                        }
                        J[n] = -tv[j]; J[n + 1] = -1.0
                        val r = e.res[j]
                        val wt = if (abs(r) <= kH) 1.0 else kH / max(abs(r), 1e-9)
                        for (p in 0 until m) {
                            val jw = J[p] * wt
                            g[p] += jw * -r
                            for (q in 0 until m) A[p * m + q] += jw * J[q]
                        }
                    }
                    var improved = false
                    var d = DoubleArray(m)
                    for (tries in 0 until 6) {
                        val Ad = A.copyOf()
                        for (p in 0 until m) Ad[p * m + p] += lam * (A[p * m + p] + 1e-9)
                        d = solveLinear(Ad, g, m) ?: break
                        val Hn = normalize(M3.mul(H, M3.mul(Ni, M3.mul(update(kind, d), N))))
                        val en = evaluate(Hn)
                        if (en != null) {
                            val c1 = cost(en, kH)
                            if (c1 < c0) {
                                H = Hn; c0 = c1; e = en
                                lam = max(lam / 3, 1e-6)
                                improved = true
                                break
                            }
                        }
                        lam *= 4
                    }
                    var big = 0.0
                    for (p in 0 until n) big = max(big, abs(d[p]))
                    if (!improved || big < 1e-5) break
                }
                // normalised correlation of the frame with the picture over the points in view
                var k = 0; var mt = 0.0; var mf = 0.0
                for (j in 0 until cnt) if (e.inside[j]) { k++; mt += tv[j]; mf += e.F[j] }
                mt /= k; mf /= k
                var stf = 0.0; var stt = 0.0; var sff = 0.0
                for (j in 0 until cnt) if (e.inside[j]) {
                    val a = tv[j] - mt; val b = e.F[j] - mf
                    stf += a * b; stt += a * a; sff += b * b
                }
                ncc = if (stt > 0 && sff > 0) stf / sqrt(stt * sff) else -1.0
            }
        } finally {
            for (x in listOf(frame32, T, M, fbM, gxM, gyM)) x.release()
        }
        return H to ncc
    }

    /** Turn (degrees, as getRotationMatrix2D) and painted-area long side (work px) of placement [H]. */
    private fun pose(H: DoubleArray, model: PaintedModel, f: Double): Pair<Double, Double> {
        val Hw = M3.mul(diag(f, f), H)
        val (x0, y0, x1, y1) = model.bbox.toList()
        val cx = (x0 + x1) / 2.0
        val cy = (y0 + y1) / 2.0
        val p = M3.apply(Hw, cx, cy)
        val q = M3.apply(Hw, cx + 1, cy)
        val r = M3.apply(Hw, cx, cy + 1)
        val ax = q[0] - p[0]; val ay = q[1] - p[1]; val bx = r[0] - p[0]; val by = r[1] - p[1]
        val scale = sqrt(abs(ax * by - ay * bx))
        return Math.toDegrees(atan2(-ay, ax)) to scale * max(x1 - x0, y1 - y0)
    }

    private fun range(from: Double, to: Double, step: Double): DoubleArray {
        val out = ArrayList<Double>()
        var v = from
        while (v < to) { out += v; v = from + out.size * step }
        return out.toDoubleArray()
    }

    /**
     * Finds the painted picture in a grey camera frame (CV_8UC1). [start]: a rough placement
     * (picture px -> frame px). It is refined first, and if that fits well enough nothing more is
     * done; otherwise the whole frame is searched (and around the start), and the best few spots
     * are refined. Null if nothing could be tried.
     */
    fun align(model: PaintedModel, frame: Mat, start: DoubleArray?, nRefine: Int = 3): Result? {
        val millis = LinkedHashMap<String, Long>()
        var t0 = System.nanoTime()
        fun lap(name: String) { val t = System.nanoTime(); millis[name] = (t - t0) / 1_000_000; t0 = t }
        var best: Result? = null
        if (start != null) {
            val (H, ncc) = refine(model, frame, normalize(start))
            best = Result(H, ncc, -1.0)
            lap("start")
            if (ncc >= ACCEPT) return Result(H, ncc, -1.0, millis)
        }
        val f = WORK_LONG.toDouble() / max(frame.cols(), frame.rows())
        val scales = range(ln(0.25 * WORK_LONG), ln(1.0 * WORK_LONG), ln(1.07)).map { exp(it) }.toDoubleArray()
        var cands = search(model, frame, range(0.0, 360.0, 6.0), scales)
        if (start != null) {
            val (a0, s0) = pose(start, model, f)
            val near = search(model, frame, range(-12.0, 12.1, 3.0).map { a0 + it }.toDoubleArray(), range(-0.25, 0.251, ln(1.06)).map { s0 * exp(it) }.toDoubleArray())
            cands = (cands + near).sortedByDescending { it.score }
        }
        lap("search")
        // the best few clearly different spots
        val (x0, y0, x1, y1) = model.bbox.toList()
        val cx = (x0 + x1) / 2.0
        val cy = (y0 + y1) / 2.0
        val picks = ArrayList<Candidate>()
        for (c in cands) {
            val p = M3.apply(c.H, cx, cy)
            val size = sqrt(abs(c.H[0] * c.H[4] - c.H[1] * c.H[3])) * max(x1 - x0, y1 - y0)
            if (picks.all { q -> val o = M3.apply(q.H, cx, cy); hypot(p[0] - o[0], p[1] - o[1]) > 0.08 * size }) picks += c
            if (picks.size == nRefine) break
        }
        // refine them in parallel; keep the best fit
        val fits = picks.parallelStream().map { c -> refine(model, frame, c.H).let { (H, ncc) -> Result(H, ncc, c.score) } }.collect(Collectors.toList())
        for (r in fits) if (best == null || r.ncc > best.ncc) best = r
        lap("refine")
        return best?.let { Result(it.H, it.ncc, it.coarse, millis) }
    }
}
