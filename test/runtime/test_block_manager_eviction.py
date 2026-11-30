"""BlockManager prefix-cache eviction order (no GPU required)."""

import unittest

from infinilm.llm.cache_manager import BlockManager
from infinilm.llm.prefix_cache import hash_block_tokens

BLOCK = 16


def block_hash(i):
    return hash_block_tokens(list(range(i * BLOCK, (i + 1) * BLOCK)))


def publish(bm, table, first_block, num_blocks):
    bm.publish_computed_blocks(
        table,
        [block_hash(i) for i in range(first_block, first_block + num_blocks)],
        0,
        num_blocks * BLOCK,
    )


def used_evictable(bm):
    """Unreferenced blocks must be exactly the evictable set."""
    unreferenced = {bid for bid in bm.used_block_ids if bm.blocks[bid].ref_count == 0}
    return unreferenced == set(bm.evictable_block_ids)


class BlockManagerEvictionTest(unittest.TestCase):
    def test_hot_prefix_survives_eviction_of_colder_blocks(self):
        bm = BlockManager(num_blocks=12, block_size=BLOCK)
        # A shared system prompt is computed first (blocks 0..2) and released.
        hot, _ = bm.allocate_slots(3 * BLOCK)
        publish(bm, hot, 0, 3)
        bm.free_blocks(hot)
        # Later requests churn the rest of the pool; their blocks are released
        # afterwards, so they are the more recently used ones for now.
        for _ in range(3):
            churn, _ = bm.allocate_slots(3 * BLOCK)
            bm.free_blocks(churn)
        self.assertEqual(bm.get_num_free_blocks(), 0)
        self.assertEqual(bm.get_total_usable_blocks(), 12)
        # The hot prefix is hit again right before memory runs out.
        hit, tokens = bm.get_computed_blocks([block_hash(i) for i in range(3)], 48)
        self.assertEqual((hit, tokens), ([0, 1, 2], 48))
        bm.free_blocks(hit)
        self.assertTrue(used_evictable(bm))

        # A new request needs three blocks: the least recently released ones go.
        fresh, _ = bm.allocate_slots(3 * BLOCK)
        self.assertTrue(used_evictable(bm))
        for block_id in hit:
            self.assertIn(block_id, bm.used_block_ids)
            self.assertEqual(bm.blocks[block_id].hash, block_hash(block_id))
        self.assertNotIn(fresh, (hit,))
        again, tokens = bm.get_computed_blocks([block_hash(i) for i in range(3)], 48)
        self.assertEqual((again, tokens), ([0, 1, 2], 48))

    def test_recency_follows_latest_release_not_allocation_order(self):
        bm = BlockManager(num_blocks=8, block_size=BLOCK)
        first, _ = bm.allocate_slots(2 * BLOCK)
        publish(bm, first, 0, 2)
        bm.free_blocks(first)
        second, _ = bm.allocate_slots(2 * BLOCK)
        publish(bm, second, 2, 2)
        bm.free_blocks(second)
        # Re-pinning the first pair and releasing it makes it the most recent.
        # A table is released tail first, which also keeps the longest valid
        # prefix chain when only part of it is evicted.
        pinned, _ = bm.get_computed_blocks([block_hash(i) for i in range(2)], 32)
        bm.free_blocks(pinned)
        self.assertEqual(list(bm.evictable_block_ids), [3, 2, 1, 0])
        self.assertTrue(bm.try_free_blocks(6))
        self.assertEqual(list(bm.free_block_ids)[-2:], [3, 2])
        self.assertEqual(bm.get_total_usable_blocks(), 8)  # 6 free + 2 cached
        again, tokens = bm.get_computed_blocks([block_hash(i) for i in range(2)], 32)
        self.assertEqual((again, tokens), ([0, 1], 32))

    def test_partial_release_keeps_block_pinned(self):
        bm = BlockManager(num_blocks=4, block_size=BLOCK)
        table, _ = bm.allocate_slots(2 * BLOCK)
        publish(bm, table, 0, 2)
        shared, _ = bm.get_computed_blocks([block_hash(i) for i in range(2)], 32)
        bm.free_blocks(table)
        # Two owners: the first release must not make the block evictable.
        self.assertEqual(bm.evictable_block_ids, {})
        self.assertEqual(bm.get_total_usable_blocks(), 2)
        self.assertFalse(bm.try_free_blocks(3))
        bm.free_blocks(shared)
        self.assertEqual(list(bm.evictable_block_ids), [1, 0])
        # Only as many blocks as needed are evicted; block 0 stays cached.
        self.assertTrue(bm.try_free_blocks(3))
        self.assertEqual(bm.get_num_free_blocks(), 3)
        self.assertEqual(list(bm.evictable_block_ids), [0])
        self.assertEqual(bm.blocks[0].hash, block_hash(0))


if __name__ == "__main__":
    unittest.main()
