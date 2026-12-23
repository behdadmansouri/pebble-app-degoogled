package com.anopticlabs.gravel.network

import java.net.NetworkInterface
import java.util.Collections
import kotlin.test.Test
import kotlin.test.assertEquals

class LanAddressesTest {
    private val none = Pair<String?, String?>(null, null)

    @Test
    fun `a null interface list gives no addresses`() {
        assertEquals(none, firstLanAddresses(null))
    }

    @Test
    fun `an empty interface list gives no addresses`() {
        assertEquals(none, firstLanAddresses(Collections.emptyEnumeration()))
    }

    @Test
    fun `loopback addresses are left out`() {
        val loopback = NetworkInterface.getNetworkInterfaces().asSequence().filter { it.isLoopback }.toList()
        assertEquals(none, firstLanAddresses(Collections.enumeration(loopback)))
    }
}
