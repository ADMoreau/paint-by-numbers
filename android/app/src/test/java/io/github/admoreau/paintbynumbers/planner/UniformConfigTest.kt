package io.github.admoreau.paintbynumbers.planner

import org.junit.Assert.assertEquals
import org.junit.Test

class UniformConfigTest {
    @Test
    fun standardSmoothingIsTheDefault() {
        assertEquals(UniformConfig(), UniformConfig().withSmoothing(1.0))
    }

    @Test
    fun lessSmoothingKeepsSmallerPatches() {
        val levels = listOf(1.0, 0.5, 0.25, 0.0).map { UniformConfig().withSmoothing(it) }
        assertEquals(listOf(0.008, 0.004, 0.002, 0.0), levels.map { it.smooth })
        for ((a, b) in levels.zipWithNext()) assert(b.minRegion < a.minRegion)
        assertEquals(UniformConfig.MIN_REGION_FLOOR, levels.last().minRegion, 1e-12)
    }
}
