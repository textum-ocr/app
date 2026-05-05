import os
import sys
import unittest


PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from app.models.job_result import (
    line_groups_to_line_map,
    line_map_to_line_groups,
    sync_live_line_groups,
    sync_live_line_map,
    transform_line_groups,
    transform_line_map,
)


class TransformLineMapTests(unittest.TestCase):
    def assert_map(self, old_lines, old_map, new_lines, expected_map):
        self.assertEqual(transform_line_map(old_lines, old_map, new_lines), expected_map)

    def test_no_change_preserves_map(self):
        self.assert_map(["a", "b", "c"], [0, 1, 2], ["a", "b", "c"], [0, 1, 2])

    def test_same_line_count_text_edit_preserves_map(self):
        self.assert_map(
            ["alpha", "beta", "gamma"],
            [0, 1, 2],
            ["alpha edited", "beta", "gamma!"],
            [0, 1, 2],
        )

    def test_clearing_text_without_removing_line_preserves_map(self):
        self.assert_map(["a", "b", "c"], [0, 1, 2], ["a", "", "c"], [0, 1, 2])

    def test_insert_blank_line_after_real_line_leaves_blank_unmapped(self):
        self.assert_map(
            ["line 1", "line 2", "line 3"],
            [0, 1, 2],
            ["line 1", "", "line 2", "line 3"],
            [0, None, 1, 2],
        )

    def test_insert_blank_line_before_first_line(self):
        self.assert_map(["line 1", "line 2"], [0, 1], ["", "line 1", "line 2"], [None, 0, 1])

    def test_insert_multiple_blank_lines_in_middle(self):
        self.assert_map(
            ["line 1", "line 2", "line 3"],
            [0, 1, 2],
            ["line 1", "line 2", "", "", "line 3"],
            [0, 1, None, None, 2],
        )

    def test_delete_inserted_blank_line_restores_following_mappings(self):
        self.assert_map(
            ["line 1", "", "line 2", "line 3"],
            [0, None, 1, 2],
            ["line 1", "line 2", "line 3"],
            [0, 1, 2],
        )

    def test_delete_mapped_line_shifts_following_lines_without_reassigning(self):
        self.assert_map(["line 1", "line 2", "line 3"], [0, 1, 2], ["line 1", "line 3"], [0, 2])

    def test_split_line_keeps_first_result_mapped(self):
        self.assert_map(
            ["alpha beta", "gamma"],
            [0, 1],
            ["alpha", "beta", "gamma"],
            [0, None, 1],
        )

    def test_merge_lines_drops_bbox_for_merged_line(self):
        self.assert_map(
            ["alpha", "beta", "gamma"],
            [0, 1, 2],
            ["alphabeta", "gamma"],
            [None, 2],
        )

    def test_duplicate_lines_keep_stable_mapping_when_blank_inserted(self):
        self.assert_map(
            ["same", "same", "next"],
            [0, 1, 2],
            ["same", "", "same", "next"],
            [0, None, 1, 2],
        )

    def test_empty_document_cases(self):
        self.assert_map([], [], [], [])
        self.assert_map([], [], ["new line"], [None])
        self.assert_map(["line"], [0], [], [])


class SyncLiveLineMapTests(unittest.TestCase):
    def test_same_line_count_edit_only_updates_live_text(self):
        line_map, live_lines = sync_live_line_map(
            previous_live_lines=["alpha", "beta", "gamma"],
            current_line_map=[0, 1, 2],
            new_lines=["alpha", "beta edited", "gamma"],
            force_realign=False,
        )
        self.assertEqual(line_map, [0, 1, 2])
        self.assertEqual(live_lines, ["alpha", "beta edited", "gamma"])

    def test_block_insertion_realigns_and_keeps_blank_unmapped(self):
        line_map, live_lines = sync_live_line_map(
            previous_live_lines=["line 1", "line 2", "line 3"],
            current_line_map=[0, 1, 2],
            new_lines=["line 1", "", "line 2", "line 3"],
            force_realign=True,
        )
        self.assertEqual(line_map, [0, None, 1, 2])
        self.assertEqual(live_lines, ["line 1", "", "line 2", "line 3"])

    def test_sequential_edit_flow_is_stable(self):
        line_map = [0, 1, 2]
        live_lines = ["line 1", "line 2", "line 3"]

        line_map, live_lines = sync_live_line_map(
            live_lines,
            line_map,
            ["line 1", "line 2 edited", "line 3"],
            force_realign=False,
        )
        self.assertEqual(line_map, [0, 1, 2])

        line_map, live_lines = sync_live_line_map(
            live_lines,
            line_map,
            ["line 1", "line 2 edited", "", "line 3"],
            force_realign=True,
        )
        self.assertEqual(line_map, [0, 1, None, 2])

        line_map, live_lines = sync_live_line_map(
            live_lines,
            line_map,
            ["line 1", "line 2 edited", "note", "line 3"],
            force_realign=False,
        )
        self.assertEqual(line_map, [0, 1, None, 2])

        line_map, live_lines = sync_live_line_map(
            live_lines,
            line_map,
            ["line 1", "note", "line 3"],
            force_realign=True,
        )
        self.assertEqual(line_map, [0, None, 2])

    def test_force_realign_false_still_repairs_length_changes(self):
        line_map, live_lines = sync_live_line_map(
            previous_live_lines=["line 1", "line 2"],
            current_line_map=[0, 1],
            new_lines=["line 1", "", "line 2"],
            force_realign=False,
        )
        self.assertEqual(line_map, [0, None, 1])
        self.assertEqual(live_lines, ["line 1", "", "line 2"])


class TransformLineGroupsTests(unittest.TestCase):
    def assert_groups(self, old_lines, old_groups, new_lines, expected_groups, expected_map=None):
        actual_groups = transform_line_groups(old_lines, old_groups, new_lines)
        self.assertEqual(actual_groups, expected_groups)
        if expected_map is not None:
            self.assertEqual(line_groups_to_line_map(actual_groups), expected_map)

    def test_merge_lines_preserves_both_source_ids_in_live_groups(self):
        self.assert_groups(
            ["alpha", "beta", "gamma"],
            [[0], [1], [2]],
            ["alphabeta", "gamma"],
            [[0, 1], [2]],
            [None, 2],
        )

    def test_uncombine_merged_line_restores_original_mappings(self):
        self.assert_groups(
            ["alphabeta", "gamma"],
            [[0, 1], [2]],
            ["alpha", "beta", "gamma"],
            [[0], [1], [2]],
            [0, 1, 2],
        )

    def test_merge_three_lines_then_split_back_to_three(self):
        self.assert_groups(
            ["a b c"],
            [[0, 1, 2]],
            ["a", "b", "c"],
            [[0], [1], [2]],
            [0, 1, 2],
        )

    def test_merge_inserted_and_mapped_lines_restores_unmapped_gap_on_split(self):
        self.assert_groups(
            ["line 1", "note+line2", "line 3"],
            [[0], [None, 1], [2]],
            ["line 1", "note", "line 2", "line 3"],
            [[0], [None], [1], [2]],
            [0, None, 1, 2],
        )

    def test_line_map_group_conversion_round_trip(self):
        line_map = [0, None, 2]
        self.assertEqual(line_map_to_line_groups(line_map), [[0], [None], [2]])
        self.assertEqual(line_groups_to_line_map([[0], [None], [2]]), line_map)


class SyncLiveLineGroupsTests(unittest.TestCase):
    def test_combine_then_uncombine_restores_original_line_ids(self):
        groups = [[0], [1], [2]]
        live_lines = ["line 1", "line 2", "line 3"]

        groups, live_lines = sync_live_line_groups(
            live_lines,
            groups,
            ["line1 line2", "line 3"],
            force_realign=True,
        )
        self.assertEqual(groups, [[0, 1], [2]])
        self.assertEqual(line_groups_to_line_map(groups), [None, 2])

        groups, live_lines = sync_live_line_groups(
            live_lines,
            groups,
            ["line 1", "line 2", "line 3"],
            force_realign=True,
        )
        self.assertEqual(groups, [[0], [1], [2]])
        self.assertEqual(line_groups_to_line_map(groups), [0, 1, 2])

    def test_combined_line_survives_same_count_text_edits_before_uncombine(self):
        groups = [[0, 1], [2]]
        live_lines = ["line1 line2", "line 3"]

        groups, live_lines = sync_live_line_groups(
            live_lines,
            groups,
            ["line1 and line2 edited", "line 3"],
            force_realign=False,
        )
        self.assertEqual(groups, [[0, 1], [2]])

        groups, live_lines = sync_live_line_groups(
            live_lines,
            groups,
            ["line 1", "line 2", "line 3"],
            force_realign=True,
        )
        self.assertEqual(groups, [[0], [1], [2]])

    def test_flat_sync_wrapper_cannot_restore_combined_history(self):
        line_map, live_lines = sync_live_line_map(
            ["line 1", "line 2", "line 3"],
            [0, 1, 2],
            ["line1 line2", "line 3"],
            force_realign=True,
        )
        self.assertEqual(line_map, [None, 2])

        line_map, live_lines = sync_live_line_map(
            live_lines,
            line_map,
            ["line 1", "line 2", "line 3"],
            force_realign=True,
        )
        self.assertEqual(line_map, [None, None, 2])


if __name__ == "__main__":
    unittest.main()