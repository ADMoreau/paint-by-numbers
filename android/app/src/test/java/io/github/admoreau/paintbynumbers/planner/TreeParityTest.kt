package io.github.admoreau.paintbynumbers.planner

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The phone's holistic planner (TreePlanner) against the desktop's tree.py on the fixture
 * (planner_fixture.json, written by android/scripts/make_planner_fixture.py).
 */
class TreeParityTest {
    private val fx = JSONObject(javaClass.classLoader!!.getResource("planner_fixture.json")!!.readText())
    private val tf = fx.getJSONObject("tree")
    private val db = PaintDb.parse(File("../../paint_by_numbers/data/paints_heavy_body.json").readText())

    private fun JSONArray.doubles() = DoubleArray(length()) { getDouble(it) }
    private fun JSONArray.ints() = IntArray(length()) { getInt(it) }
    private fun bits(s: String) = BooleanArray(s.length) { s[it] == '1' }

    private val paints: List<Paint> by lazy {
        val names = fx.getJSONObject("plan").getJSONArray("paints").let { a -> List(a.length()) { a.getString(it) } }
        val ks = fx.getJSONArray("paints").let { a -> List(a.length()) { a.getJSONObject(it) } }.associateBy { it.getString("name") }
        names.map { n -> db.first { it.name == n }.copy(K = ks.getValue(n).getJSONArray("K").doubles(), S = ks.getValue(n).getJSONArray("S").doubles()) }
    }
    private val bg = DoubleArray(Bands.N).also { ColorMath.srgbToWorking(128 / 255.0, 128 / 255.0, 128 / 255.0, it) }
    private val centers by lazy { tf.getJSONArray("centers").let { a -> DoubleArray(3 * a.length()) { a.getJSONArray(it / 3).getDouble(it % 3) } } }
    private val labels by lazy { tf.getJSONArray("labels").ints() }

    private fun config(): TreeConfig {
        val c = tf.getJSONObject("config")
        return TreeConfig(
            layers = c.getInt("layers"), nColors = c.getInt("n_colors"), beam = c.getInt("beam"), improvePasses = c.getInt("improve_passes"),
            smooth = c.getDouble("smooth"), minRegion = c.getDouble("min_region"), keepLong = c.getDouble("keep_long"),
        )
    }

    private fun target(): Target {
        val p = fx.getJSONObject("plan")
        val px = p.getJSONArray("pixels").let { a -> IntArray(a.length()) { a.getInt(it) or (0xFF shl 24) } }
        return Target.fromArgb(p.getInt("w"), p.getInt("h"), px)
    }

    @Test
    fun selectionMatchesDesktop() {
        val k = centers.size / 3
        val counts = IntArray(k).also { c -> for (l in labels) c[l]++ }
        val log = ArrayList<String>()
        val sel = TreePlanner(paints, bg, config(), { log += it }).select(centers, counts, k)
        log.forEach(::println)
        assertEquals(tf.getDouble("baseline"), sel.baseline, 1e-6)
        val stack = tf.getJSONArray("stack")
        assertEquals(stack.length(), sel.layers.size)
        val weights = config().weights.sorted()
        for (i in 0 until stack.length()) {
            val want = stack.getJSONObject(i)
            assertEquals("layer $i paint", want.getString("paint"), paints[sel.layers[i].paint].name)
            assertEquals("layer $i coats", want.getDouble("coats"), weights[sel.layers[i].weight], 0.0)
            assertEquals("layer $i parent", want.getInt("parent"), sel.layers[i].parent)
        }
        assertEquals(tf.getDouble("score"), sel.score, 1e-6)
        assertEquals(tf.getJSONArray("nodes").ints().toList(), sel.nodes.toList())
        val rounds = tf.getJSONArray("rounds")
        assertEquals(rounds.length(), sel.rounds.size)
        for (i in 0 until rounds.length()) {
            val r = rounds.getJSONObject(i)
            assertEquals(r.getString("paint"), sel.rounds[i].paint)
            assertEquals(r.getInt("position"), sel.rounds[i].position)
            assertEquals(r.getInt("parent"), sel.rounds[i].parent)
            assertEquals(r.getDouble("rms_error"), sel.rounds[i].rmsError, 1e-6)
        }
    }

    @Test
    fun regionsMatchDesktop() {
        val k = centers.size / 3
        val plan = TreePlanner(paints, bg, config()).plan(target(), KMeans.Result(centers, k, labels))
        println("mean ΔE %.3f (desktop %.3f), from colours %.3f (desktop %.3f)".format(
            plan.meanError, tf.getDouble("mean_error"), plan.meanErrorFromColors, tf.getDouble("mean_error_from_colors")))
        assertEquals(tf.getDouble("mean_error_from_colors"), plan.meanErrorFromColors, 1e-3)
        assertEquals(tf.getDouble("mean_error"), plan.meanError, 0.05)
        val regions = tf.getJSONArray("regions")
        assertEquals(regions.length(), plan.layers.size)
        assertEquals(tf.getJSONArray("stack").let { s -> List(s.length()) { s.getJSONObject(it).getInt("parent") } }, plan.parents)
        for (i in 0 until regions.length()) {
            val want = bits(regions.getString(i))
            val same = want.indices.count { want[it] == plan.regions[i][it] }
            println("layer $i: ${want.size - same} of ${want.size} pixels differ")
            assertTrue("layer $i: ${want.size - same} pixels differ", same >= 0.99 * want.size)
        }
    }

    @Test
    fun regionsFormAValidTree() {
        val k = centers.size / 3
        val plan = TreePlanner(paints, bg, config()).plan(target(), KMeans.Result(centers, k, labels))
        val parents = plan.parents!!
        for ((i, q) in parents.withIndex()) {
            assertTrue(q < i)
            assertTrue("layer $i is empty", plan.regions[i].any { it })
            if (q >= 0) assertFalse("layer $i spills outside layer $q", plan.regions[i].indices.any { plan.regions[i][it] && !plan.regions[q][it] })
            for (j in i + 1 until parents.size) if (parents[j] == q) {
                assertFalse("siblings $i and $j overlap", plan.regions[i].indices.any { plan.regions[i][it] && plan.regions[j][it] })
            }
        }
    }

    @Test
    fun cleanMatchesDesktop() {
        val c = fx.getJSONObject("clean_tree")
        val node = c.getJSONArray("node").ints()
        val parents = c.getJSONArray("parents").ints().toList()
        TreePlanner.clean(node, c.getInt("w"), c.getInt("h"), parents, c.getInt("min_area"), c.getInt("keep_long"))
        assertEquals(c.getJSONArray("out").ints().toList(), node.toList())
    }

    @Test
    fun placesKeepParentsBeforeChildren() {
        val start = listOf(TreeLayer(0, 0, -1), TreeLayer(1, 1, 0), TreeLayer(2, 0, -1), TreeLayer(0, 1, 1))
        val places = TreePlanner.places(start)
        assertEquals(TreePlanner.Mode.entries.toSet(), places.map { it.mode }.toSet())
        for (at in places) {
            val (new, old) = TreePlanner.place(start, TreeLayer(5, 2, at.parent), at)
            assertEquals(5, new.size)
            val pos = old.indexOf(-1)
            assertEquals(TreeLayer(5, 2, at.parent), new[pos])
            for ((i, l) in new.withIndex()) assertTrue(l.parent < i)
            for ((i, o) in old.withIndex()) if (o >= 0) assertEquals(start[o].paint, new[i].paint)
        }
    }
}
