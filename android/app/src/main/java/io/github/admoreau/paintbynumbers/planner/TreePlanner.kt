package io.github.admoreau.paintbynumbers.planner

import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/** What the plan writer needs from either planner's settings. */
sealed interface PlanSettings {
    val layers: Int
    val weights: List<Double>
    val nColors: Int
    val paintCost: Double
    val smooth: Double
    val edge: Double
    val minRegion: Double
}

/**
 * Holistic layers, ported from the desktop planner's tree.py: the layers form a tree that builds up
 * like a pyramid. Every layer lies inside an earlier one (its parent) or on the bare canvas, and
 * layers with the same parent don't overlap, so each pixel sits at one node of the tree and gets
 * the layers on the path to it: a broad block-in first, then smaller areas inside it.
 *
 * The plan is judged at every stage, not only when finished: each pixel's cost for a node is its
 * final ΔE + [paintCost] per coat + [stageWeight] times its mean ΔE over all n + 1 stages.
 */
data class TreeConfig(
    override val layers: Int = 25,
    override val weights: List<Double> = listOf(0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
    val maxPaints: Int? = null,
    override val nColors: Int = 128,
    val seed: Int = 0,
    override val paintCost: Double = 0.1, // ΔE charged per coat
    val stageWeight: Double = 0.6, // weight of each pixel's mean ΔE over all stages of the painting
    val areaPower: Double = 1.0, // colours count by their pixel count to this power (0: all equal)
    val beam: Int = 4, // trees kept each round
    val minGain: Double = 0.01, // score a layer must save to be added
    val improvePasses: Int = 2,
    override val smooth: Double = 0.008, // region smoothing radius, fraction of the long side; 0 = off
    override val edge: Double = 5.0, // ΔE: image colour changes bigger than this are edges regions may follow
    override val minRegion: Double = 0.0003, // smallest patch or hole kept, fraction of the image area
    val keepLong: Double = 0.02, // patches at least this long (fraction of the long side) are kept however small
) : PlanSettings {
    /** Region smoothing at [level] times the standard, as [UniformConfig.withSmoothing]. */
    fun withSmoothing(level: Double): TreeConfig = UniformConfig().withSmoothing(level).let { copy(smooth = it.smooth, minRegion = it.minRegion) }

    companion object {
        const val MAX_LAYERS = 50
    }
}

/** The layer choice on the image's colours (see [TreePlanner.select]). */
class TreeSelection(
    val layers: List<TreeLayer>, // bottom first
    val nodes: IntArray, // per colour: its node, 0 the canvas, i + 1 layer i
    val score: Double,
    val rmsError: Double,
    val baseline: Double,
    val rounds: List<UniformPlan.Round>,
)

/** A layer of a tree: paint index, weight index, and the layer it lies inside (-1: the canvas). */
data class TreeLayer(val paint: Int, val weight: Int, val parent: Int)

class TreePlanner(
    private val paints: List<Paint>,
    private val background: DoubleArray,
    private val config: TreeConfig = TreeConfig(),
    private val progress: (String) -> Unit = {},
    private val cancelled: () -> Boolean = { false },
) {
    private val weights = config.weights.toSortedSet().toList()
    private val coefs = paints.map { Km.Coefficients(it.K, it.S) }
    private val options = paints.indices.flatMap { p -> weights.indices.map { p to it } } // paint major, weight minor
    private val m = options.size

    init {
        require(paints.isNotEmpty()) { "no paints to choose from" }
        require(config.layers >= 1) { "layers must be at least 1" }
        require(weights.isNotEmpty() && weights[0] > 0) { "weights must be positive" }
        require(config.beam >= 1) { "beam must be at least 1" }
        require(config.maxPaints == null || config.maxPaints >= 1) { "maxPaints must be at least 1" }
    }

    private fun check() {
        if (cancelled()) throw UniformPlanner.Cancelled()
    }

    fun plan(target: Target, clusters: KMeans.Result? = null): UniformPlan {
        val km = clusters ?: run {
            progress("finding the image's main colours")
            KMeans.cluster(target.lab, target.colorKey, config.nColors, config.seed)
        }
        check()
        val counts = IntArray(km.k).also { c -> for (l in km.labels) c[l]++ }
        val sel = select(km.centers, counts, km.k)
        progress("drawing regions for ${sel.layers.size} layers at ${target.w}x${target.h}")
        return solve(target, km.labels, sel, km.k)
    }

    // ------------------------------------------------------------ choosing the layers

    /** One run of the choice on k colours: their Lab [centers] (k x 3) and weights [cw] (sum 1). */
    private inner class Chooser(val centers: DoubleArray, val cw: DoubleArray, val k: Int) {
        /** Colour (k x N per node) and ΔE (k per node) of every node of [tree]. */
        fun render(tree: List<TreeLayer>): Pair<Array<DoubleArray>, Array<DoubleArray>> {
            val n = tree.size
            val R = Array(n + 1) { DoubleArray(k * N) }
            val E = Array(n + 1) { DoubleArray(k) }
            for (c in 0 until k) background.copyInto(R[0], c * N)
            for ((i, l) in tree.withIndex()) {
                val co = coefs[l.paint]
                val t = weights[l.weight]
                val below = R[l.parent + 1]
                for (q in 0 until k * N) R[i + 1][q] = co.layer(below[q], t, q % N)
            }
            for (v in 0..n) for (c in 0 until k) E[v][c] = ColorMath.deltaE(R[v], c * N, centers[3 * c], centers[3 * c + 1], centers[3 * c + 2])
            return R to E
        }

        /**
         * Per colour, the cheapest node of a tree with [n] layers: parents [par] (node of each
         * layer's parent), coats [coat] per layer and node ΔE [e] (n + 1; scratch [coats], [before]).
         * Returns the node; its ΔE and mean stage ΔE are left in [out] (0 and 1).
         */
        fun bestNode(n: Int, par: IntArray, coat: DoubleArray, e: DoubleArray, coats: DoubleArray, before: DoubleArray, out: DoubleArray): Int {
            coats[0] = 0.0
            before[0] = 0.0
            for (i in 0 until n) {
                val u = par[i]
                coats[i + 1] = coats[u] + coat[i]
                before[i + 1] = before[u] + (i + 1 - u) * e[u]
            }
            var best = 0
            var bestCost = Double.POSITIVE_INFINITY
            var bestStage = 0.0
            for (v in 0..n) {
                val ms = (before[v] + (n + 1 - v) * e[v]) / (n + 1)
                val cost = e[v] + config.paintCost * coats[v] + config.stageWeight * ms
                if (cost < bestCost) {
                    bestCost = cost; best = v; bestStage = ms
                }
            }
            out[0] = e[best]
            out[1] = bestStage
            return best
        }

        /** (score, weighted RMS final ΔE, node per colour) of [tree]. */
        fun evaluate(tree: List<TreeLayer>): Triple<Double, Double, IntArray> {
            val (_, E) = render(tree)
            val n = tree.size
            val par = IntArray(n) { tree[it].parent + 1 }
            val coat = DoubleArray(n) { weights[tree[it].weight] }
            val e = DoubleArray(n + 1)
            val coats = DoubleArray(n + 1)
            val before = DoubleArray(n + 1)
            val out = DoubleArray(2)
            val nodes = IntArray(k)
            var ss = 0.0
            var st = 0.0
            for (c in 0 until k) {
                for (v in 0..n) e[v] = E[v][c]
                nodes[c] = bestNode(n, par, coat, e, coats, before, out)
                ss += cw[c] * out[0] * out[0]
                st += cw[c] * out[1]
            }
            val rms = sqrt(ss)
            return Triple(rms + config.stageWeight * st, rms, nodes)
        }

        fun allowed(tree: List<TreeLayer>): BooleanArray {
            val used = tree.map { it.paint }.toSet()
            if (config.maxPaints == null || used.size < config.maxPaints) return BooleanArray(m) { true }
            return BooleanArray(m) { options[it].first in used }
        }

        /**
         * Score and RMS of every option in every place (place-major, m per place). Only the new
         * layer and the subtree it adopts are painted; every other node keeps its colour.
         */
        fun additions(tree: List<TreeLayer>, R: Array<DoubleArray>, E: Array<DoubleArray>): Triple<DoubleArray, DoubleArray, List<Place>> {
            val places = places(tree)
            val n = tree.size
            val ok = allowed(tree)
            val scores = DoubleArray(places.size * m) { Double.POSITIVE_INFINITY }
            val rmss = DoubleArray(places.size * m) { Double.POSITIVE_INFINITY }
            val shapes = places.map { place(tree, TreeLayer(0, 0, it.parent), it) }
            Parallel.forEach(places.size * m) { f ->
                if (f % 256 == 0) check()
                val g = f / m
                val o = f % m
                if (!ok[o]) return@forEach
                val (new, old) = shapes[g]
                val pos = old.indexOf(-1)
                val (op, ow) = options[o]
                val par = IntArray(n + 1) { new[it].parent + 1 }
                val coat = DoubleArray(n + 1) { if (it == pos) weights[ow] else weights[new[it].weight] }
                val changed = BooleanArray(n + 1)
                changed[pos] = true
                for (j in pos + 1..n) if (new[j].parent >= 0 && changed[new[j].parent]) changed[j] = true
                val rbuf = DoubleArray((n + 1) * N)
                val e = DoubleArray(n + 2)
                val coats = DoubleArray(n + 2)
                val before = DoubleArray(n + 2)
                val out = DoubleArray(2)
                var ss = 0.0
                var st = 0.0
                for (c in 0 until k) {
                    e[0] = E[0][c]
                    for (j in 0..n) {
                        if (!changed[j]) {
                            e[j + 1] = E[old[j] + 1][c]
                            continue
                        }
                        val q = new[j].parent
                        val (below, bo) = if (q >= 0 && changed[q]) rbuf to q * N else R[if (q < 0) 0 else old[q] + 1] to c * N
                        val co = coefs[if (j == pos) op else new[j].paint]
                        val t = weights[if (j == pos) ow else new[j].weight]
                        for (b in 0 until N) rbuf[j * N + b] = co.layer(below[bo + b], t, b)
                        e[j + 1] = ColorMath.deltaE(rbuf, j * N, centers[3 * c], centers[3 * c + 1], centers[3 * c + 2])
                    }
                    bestNode(n + 1, par, coat, e, coats, before, out)
                    ss += cw[c] * out[0] * out[0]
                    st += cw[c] * out[1]
                }
                rmss[f] = sqrt(ss)
                scores[f] = rmss[f] + config.stageWeight * st
            }
            return Triple(scores, rmss, places)
        }
    }

    /** Where a new layer can go: as a leaf right after its [parent] layer (or the canvas, -1), as a leaf painted last, or between the parent and all its children. */
    data class Place(val parent: Int, val mode: Mode)

    enum class Mode { AFTER, LAST, UNDER }

    private class Beam(val score: Double, val rms: Double, val tree: List<TreeLayer>, val rounds: List<UniformPlan.Round>)

    /** Chooses up to [TreeConfig.layers] layers on the colours [centers] (k x 3 Lab) with pixel counts [counts]. */
    fun select(centers: DoubleArray, counts: IntArray, k: Int): TreeSelection {
        val cw = DoubleArray(k) { max(counts[it], 1).toDouble().pow(config.areaPower) }
        val total = cw.sum()
        for (c in 0 until k) cw[c] /= total
        val ch = Chooser(centers, cw, k)
        val (baseScore, baseline, _) = ch.evaluate(emptyList())
        progress("background alone: RMS error %.2f, score %.2f".format(baseline, baseScore))
        var beams = listOf(Beam(baseScore, baseline, emptyList(), emptyList()))
        while (beams[0].tree.size < config.layers) {
            check()
            val pool = ArrayList<Beam>()
            for (b in beams) {
                val (R, E) = ch.render(b.tree)
                val (s, rms, places) = ch.additions(b.tree, R, E)
                val order = s.indices.sortedWith(compareBy<Int> { s[it] }.thenBy { it }).take(3 * config.beam)
                for (f in order) {
                    if (!s[f].isFinite()) break
                    val pl = places[f / m]
                    val (p, w) = options[f % m]
                    val (new, old) = place(b.tree, TreeLayer(p, w, pl.parent), pl)
                    val rd = UniformPlan.Round(paints[p].name, weights[w], old.indexOf(-1), rms[f], pl.parent)
                    pool += Beam(s[f], rms[f], new, b.rounds + rd)
                }
            }
            val sorted = pool.sortedBy { it.score } // stable: ties keep beam order, then candidate order
            val seen = HashSet<List<TreeLayer>>()
            val next = ArrayList<Beam>()
            for (e in sorted) {
                if (!seen.add(e.tree)) continue
                next += e
                if (next.size == config.beam) break
            }
            val gain = if (next.isEmpty()) 0.0 else beams[0].score - next[0].score
            if (next.isEmpty() || gain < config.minGain) {
                progress("stop at ${beams[0].tree.size} layers: another layer would save only %.3f".format(gain))
                break
            }
            beams = next
            val best = beams[0]
            val last = best.rounds.last()
            progress("layer ${best.tree.size}: ${last.paint} at ${UniformPlanner.fmt(last.coats)} coats " +
                (if (last.parent!! < 0) "on the canvas" else "inside layer ${last.parent + 1}") + ", RMS error %.2f".format(best.rms))
        }

        var score = beams[0].score
        var tree = beams[0].tree
        for (pass in 0 until config.improvePasses) {
            var improved = false
            for (i in tree.indices) {
                check()
                val ok = ch.allowed(tree.subList(0, i) + tree.subList(i + 1, tree.size))
                val cur = tree
                val cands = options.indices.filter { o -> ok[o] && options[o] != (cur[i].paint to cur[i].weight) }
                val trees = cands.map { o -> cur.toMutableList().also { t -> t[i] = TreeLayer(options[o].first, options[o].second, cur[i].parent) } }
                val res = arrayOfNulls<Triple<Double, Double, IntArray>>(trees.size)
                Parallel.forEach(trees.size) { res[it] = ch.evaluate(trees[it]) }
                for ((j, t) in trees.withIndex()) { // as tree.py: each better option replaces the last
                    val s = res[j]!!.first
                    if (s < score - 1e-6) {
                        val oldL = tree[i]
                        tree = t; score = s; improved = true
                        progress("improve: layer ${i + 1} ${paints[oldL.paint].name} ${UniformPlanner.fmt(weights[oldL.weight])} -> " +
                            "${paints[t[i].paint].name} ${UniformPlanner.fmt(weights[t[i].weight])} coats, score %.3f".format(s))
                    }
                }
            }
            if (!improved) break
        }
        val (s, r, nodes) = ch.evaluate(tree)
        return TreeSelection(tree, nodes, s, r, baseline, beams[0].rounds)
    }

    // ------------------------------------------------------------ regions at full resolution

    /** Each layer's region per pixel, starting from its colours' nodes; layers left empty are dropped. */
    fun solve(target: Target, labels: IntArray, sel: TreeSelection, k: Int): UniformPlan {
        val w = target.w
        val h = target.h
        val np = w * h
        var tree = sel.layers
        var n = tree.size
        val lab = target.lab
        // each node's cost per pixel, and the error at the colours' nodes
        val cost = Array(n + 1) { FloatArray(np) }
        val err0 = FloatArray(np)
        val par = IntArray(n) { tree[it].parent + 1 }
        val coat = DoubleArray(n) { weights[tree[it].weight] }
        Parallel.forChunks(np) { from, to ->
            val r = DoubleArray((n + 1) * N)
            val e = DoubleArray(n + 1)
            val coats = DoubleArray(n + 1)
            val before = DoubleArray(n + 1)
            for (p in from until to) {
                val l = lab[3 * p].toDouble()
                val a = lab[3 * p + 1].toDouble()
                val b = lab[3 * p + 2].toDouble()
                background.copyInto(r)
                e[0] = ColorMath.deltaE(r, 0, l, a, b)
                for (i in 0 until n) {
                    val co = coefs[tree[i].paint]
                    val t = coat[i]
                    val u = par[i] * N
                    for (q in 0 until N) r[(i + 1) * N + q] = co.layer(r[u + q], t, q)
                    e[i + 1] = ColorMath.deltaE(r, (i + 1) * N, l, a, b)
                    coats[i + 1] = coats[par[i]] + t
                    before[i + 1] = before[par[i]] + (i + 1 - par[i]) * e[par[i]]
                }
                for (v in 0..n) cost[v][p] = (e[v] + config.paintCost * coats[v] + config.stageWeight * (before[v] + (n + 1 - v) * e[v]) / (n + 1)).toFloat()
                err0[p] = e[sel.nodes[labels[p]]].toFloat()
            }
        }
        check()
        val radius = Math.rint(config.smooth * max(w, h)).toInt()
        val filter = if (radius > 0) GuidedFilter(lab, w, h, radius, config.edge * config.edge) else null
        val node = IntArray(np)
        val best = FloatArray(np) { Float.POSITIVE_INFINITY }
        val d = DoubleArray(np)
        for (v in 0..n) {
            check()
            val cv = cost[v]
            for (p in 0 until np) d[p] = cv[p].toDouble()
            filter?.apply(d, d)
            for (p in 0 until np) {
                val f = d[p].toFloat()
                if (f < best[p]) { best[p] = f; node[p] = v }
            }
            cost[v] = FloatArray(0) // free it
        }
        clean(node, w, h, tree.map { it.parent }, Math.rint(config.minRegion * w * h).toInt(), Math.rint(config.keepLong * max(w, h)).toInt())

        val path = paths(tree.map { it.parent })
        var regions = List(n) { i -> BooleanArray(np) { path[node[it]][i] } }
        val keep = regions.indices.filter { i -> regions[i].any { it } }
        if (keep.size < n) {
            progress("dropping ${n - keep.size} layer(s) left with no region after smoothing")
            val renumber = keep.withIndex().associate { (new, old) -> old to new }
            tree = keep.map { tree[it].copy(parent = if (tree[it].parent >= 0) renumber.getValue(tree[it].parent) else -1) }
            regions = keep.map { regions[it] }
            n = keep.size
        }
        val preview = FloatArray(N * np)
        val err = FloatArray(np)
        Parallel.forChunks(np) { from, to ->
            val r = DoubleArray(N)
            for (p in from until to) {
                background.copyInto(r)
                for (i in 0 until n) if (regions[i][p]) {
                    val co = coefs[tree[i].paint]
                    val t = weights[tree[i].weight]
                    for (c in 0 until N) r[c] = co.layer(r[c], t, c)
                }
                for (c in 0 until N) preview[N * p + c] = r[c].toFloat()
                err[p] = ColorMath.deltaE(r, 0, lab[3 * p].toDouble(), lab[3 * p + 1].toDouble(), lab[3 * p + 2].toDouble()).toFloat()
            }
        }
        val mean = err.sumOf { it.toDouble() } / np
        val mean0 = err0.sumOf { it.toDouble() } / np
        progress("regions: mean ΔE %.2f from the colours' nodes, %.2f after smoothing".format(mean0, mean))
        return UniformPlan(
            w, h, tree.map { Layer(paints[it.paint], weights[it.weight]) }, regions, background.copyOf(), preview, err,
            mean, err.maxOrNull()?.toDouble() ?: 0.0, mean0, sel.baseline, k, sel.rounds, parents = tree.map { it.parent },
        )
    }

    companion object {
        private const val N = Bands.N

        /** Where a new layer can go in [tree], in a fixed order (as tree.py's _places). */
        fun places(tree: List<TreeLayer>): List<Place> {
            val n = tree.size
            val out = ArrayList<Place>()
            for (p in -1 until n) {
                out += Place(p, Mode.AFTER)
                if (p + 1 < n) out += Place(p, Mode.LAST)
                if (tree.any { it.parent == p }) out += Place(p, Mode.UNDER)
            }
            return out
        }

        /** [tree] with [layer] added at [at]; and per layer of the new tree, its index in the old one (-1: the new layer). */
        fun place(tree: List<TreeLayer>, layer: TreeLayer, at: Place): Pair<List<TreeLayer>, IntArray> {
            val n = tree.size
            if (at.mode == Mode.LAST) return (tree + layer.copy(parent = at.parent)) to IntArray(n + 1) { if (it < n) it else -1 }
            val pos = at.parent + 1
            val new = tree.map { l ->
                val q = if (l.parent < pos) l.parent else l.parent + 1
                l.copy(parent = if (at.mode == Mode.UNDER && l.parent == at.parent) pos else q)
            }.toMutableList()
            new.add(pos, layer.copy(parent = at.parent))
            return new to IntArray(n + 1) { if (it < pos) it else if (it == pos) -1 else it - 1 }
        }

        /** (n + 1) x n: whether layer i is on the path from the canvas to node v. */
        fun paths(parents: List<Int>): Array<BooleanArray> {
            val n = parents.size
            val path = Array(n + 1) { BooleanArray(n) }
            for ((i, q) in parents.withIndex()) {
                if (q >= 0) path[q + 1].copyInto(path[i + 1])
                path[i + 1][i] = true
            }
            return path
        }

        /**
         * Removes small patches and fills small holes in every layer's region, keeping the tree
         * valid (as tree.py's clean_tree). [node]: each pixel's node, changed in place. For each
         * layer, deepest first: a patch of its region (8-connected) smaller than [minArea] goes back
         * to the parent, unless its bounding box is at least [keepLong] long; a hole (4-connected)
         * smaller than [minArea] made only of bare parent is taken into the layer. Twice over.
         */
        fun clean(node: IntArray, w: Int, h: Int, parents: List<Int>, minArea: Int, keepLong: Int) {
            val n = parents.size
            if (n == 0 || minArea <= 1) return
            val path = paths(parents)
            val np = w * h
            val inRegion = BooleanArray(np)
            val seen = BooleanArray(np)
            val stack = IntArray(np)
            val members = IntArray(np)
            repeat(2) {
                for (i in n - 1 downTo 0) {
                    val up = parents[i] + 1
                    for (p in 0 until np) inRegion[p] = path[node[p]][i]
                    for (value in booleanArrayOf(true, false)) {
                        seen.fill(false)
                        for (start in 0 until np) {
                            if (inRegion[start] != value || seen[start]) continue
                            var top = 0
                            var count = 0
                            var x0 = w; var x1 = -1; var y0 = h; var y1 = -1
                            var bare = true
                            stack[top++] = start
                            seen[start] = true
                            while (top > 0) {
                                val p = stack[--top]
                                members[count++] = p
                                val x = p % w
                                val y = p / w
                                if (x < x0) x0 = x
                                if (x > x1) x1 = x
                                if (y < y0) y0 = y
                                if (y > y1) y1 = y
                                if (node[p] != up) bare = false
                                for (dy in -1..1) for (dx in -1..1) {
                                    if (dx == 0 && dy == 0) continue
                                    if (!value && dx != 0 && dy != 0) continue // holes: 4-connected
                                    val nx = x + dx
                                    val ny = y + dy
                                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue
                                    val q = ny * w + nx
                                    if (inRegion[q] == value && !seen[q]) {
                                        seen[q] = true
                                        stack[top++] = q
                                    }
                                }
                            }
                            if (count >= minArea) continue
                            if (value) {
                                if (keepLong > 0 && max(x1 - x0 + 1, y1 - y0 + 1) >= keepLong) continue
                                for (j in 0 until count) node[members[j]] = up
                            } else if (bare) {
                                for (j in 0 until count) node[members[j]] = i + 1
                            }
                        }
                        // the holes are found in the region after its specks are gone
                        if (value) for (p in 0 until np) inRegion[p] = path[node[p]][i]
                    }
                }
            }
        }
    }
}
