package io.github.admoreau.paintbynumbers.align

import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.admoreau.paintbynumbers.tracking.M3
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.BeforeClass
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlin.math.hypot

/**
 * The painted snap: the Kotlin port must find the picture where the Python prototype does
 * (`prototypes/sketch_align/export_painted_case.py` writes the case), on the same grey frame.
 * `local/painted*` is a frame of the user's own painting, so it stays out of git; skipped when absent.
 */
@RunWith(AndroidJUnit4::class)
class PaintedAlignTest {
    companion object {
        @BeforeClass
        @JvmStatic
        fun load() = check(OpenCVLoader.initLocal()).let { }
    }

    private val ctx = InstrumentationRegistry.getInstrumentation().context
    private fun has(path: String) = runCatching { ctx.assets.open(path).close() }.isSuccess

    private fun gray(path: String): Mat {
        val rgba = Mat()
        Utils.bitmapToMat(ctx.assets.open(path).use { BitmapFactory.decodeStream(it) }, rgba)
        return Mat().also { Imgproc.cvtColor(rgba, it, Imgproc.COLOR_RGBA2GRAY); rgba.release() }
    }

    private fun matrix(o: Any): DoubleArray {
        val a = (o as? JSONObject)?.getJSONArray("H") ?: o as org.json.JSONArray
        return DoubleArray(9) { a.getDouble(it) }
    }

    /** Median distance (frame px) between where two placements put the painted area's pixels. */
    private fun apart(model: PaintedModel, a: DoubleArray, b: DoubleArray): Double {
        val m = ByteArray(model.width * model.height).also { model.mask.get(0, 0, it) }
        val d = ArrayList<Double>()
        val pa = DoubleArray(2)
        val pb = DoubleArray(2)
        for (i in m.indices step 37) if (m[i].toInt() != 0) {
            val x = (i % model.width).toDouble()
            val y = (i / model.width).toDouble()
            M3.apply(a, x, y, pa)
            M3.apply(b, x, y, pb)
            d += hypot(pa[0] - pb[0], pa[1] - pb[1])
        }
        d.sort()
        return d[d.size / 2]
    }

    @Test
    fun matchesPrototype() {
        assumeTrue("local/painted* not present", has("local/painted.json"))
        val info = JSONObject(ctx.assets.open("local/painted.json").bufferedReader().readText())
        val frame = gray("local/painted_frame.png")
        val bitmap = ctx.assets.open("local/painted_picture.png").use { BitmapFactory.decodeStream(it) }
        val background = Integer.parseInt(info.getString("background").removePrefix("#"), 16)
        var t = System.nanoTime()
        val model = PaintedModel.fromBitmap(bitmap, background)
        val tModel = (System.nanoTime() - t) / 1_000_000
        val bbox = info.getJSONArray("bbox")
        assertArrayEquals("painted area's box", IntArray(4) { bbox.getInt(it) }, model.bbox)
        assertEquals(info.getDouble("painted_share"), model.paintedShare, 1e-3)

        t = System.nanoTime()
        val free = PaintedAligner.align(model, frame, null)
        val tFree = (System.nanoTime() - t) / 1_000_000
        assertNotNull(free)
        val freePy = info.getJSONObject("free")
        val dFree = apart(model, free!!.H, matrix(freePy))
        Log.i("PaintedAlignTest", "model $tModel ms; free: $tFree ms ${free.millis}, ncc %.3f (python %.3f), search %.3f (python %.3f), %.2f px from python"
            .format(free.ncc, freePy.getDouble("ncc"), free.coarse, freePy.getDouble("coarse"), dFree))

        t = System.nanoTime()
        val snapped = PaintedAligner.align(model, frame, matrix(info.getJSONArray("start")))
        val tSnap = (System.nanoTime() - t) / 1_000_000
        assertNotNull(snapped)
        val snapPy = info.getJSONObject("snapped")
        val dSnap = apart(model, snapped!!.H, matrix(snapPy))
        Log.i("PaintedAlignTest", "from start: $tSnap ms ${snapped.millis}, ncc %.3f (python %.3f), %.2f px from python".format(snapped.ncc, snapPy.getDouble("ncc"), dSnap))

        assertTrue("found with no help: %.2f px from the prototype".format(dFree), dFree < 2.0)
        assertTrue("snapped from a start: %.2f px from the prototype".format(dSnap), dSnap < 2.0)
        assertEquals(freePy.getDouble("ncc"), free.ncc, 0.01)
        assertTrue("found", free.ncc > PaintedAligner.FOUND)
        model.release()
        frame.release()
    }
}
