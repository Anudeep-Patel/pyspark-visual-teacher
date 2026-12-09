import unittest
from unittest.mock import patch

from app import _build_scenes, _player_refresh_interval
from pyspark_teacher.animation import build_scene
from pyspark_teacher.csv_io import parse_value, read_csv, rows_to_csv
from pyspark_teacher.engine import execute_pipeline
from pyspark_teacher.parser import PipelineError, parse_pipeline
from pyspark_teacher.renderer import (
    _operation_code_html,
    _struct_progress_html,
    render_operation_code,
)
from streamlit.testing.v1 import AppTest


def _render_scenes_in_streamlit(scenes):
    from pyspark_teacher.renderer import render_scene

    for scene in scenes:
        for frame_index in range(len(scene.frames)):
            render_scene(scene, frame_index)


class PipelineTests(unittest.TestCase):
    def test_all_supported_scene_frames_render_without_exceptions(self):
        examples = (
            (
                'result = df.filter("score > 1")',
                [{"score": 0}, {"score": 2}],
                {},
            ),
            (
                'result = df.groupBy("team").agg('
                'F.collect_set("name").alias("names"),'
                'F.collect_list("name").alias("all"),'
                'F.max(F.struct("score", "name")).alias("best"))',
                [
                    {"team": "a", "name": "x", "score": 1},
                    {"team": "a", "name": "x", "score": 2},
                ],
                {},
            ),
            (
                'result = df.select(F.array_sort("values").alias("values"))',
                [{"values": [2, 1]}],
                {},
            ),
            (
                'result = df.join(df2, on="id", how="left")',
                [{"id": 1}],
                {"df2": [{"id": 1, "name": "x"}]},
            ),
            (
                'result = df.withColumn("rank", F.row_number().over('
                'Window.partitionBy("team").orderBy("score")))',
                [{"team": "a", "score": 1}],
                {},
            ),
            (
                'result = df.orderBy("score")',
                [{"score": 2}, {"score": 1}],
                {},
            ),
            (
                'result = df.withColumn("next", F.col("score") + 1)',
                [{"score": 1}],
                {},
            ),
            (
                'result = df.count()',
                [{"score": 1}],
                {},
            ),
        )
        scenes = []
        for code, rows, dataframes in examples:
            pipeline = parse_pipeline(code)
            result = execute_pipeline(pipeline, rows, dataframes)
            scenes.extend(_build_scenes(result, pipeline))

        app = AppTest.from_function(
            _render_scenes_in_streamlit,
            args=(scenes,),
            default_timeout=30,
        ).run()
        self.assertEqual(
            [exception.message for exception in app.exception],
            [],
        )

    def test_group_by_frames_accumulate_interleaved_identical_keys(self):
        rows = (
            {"player_id": 101, "row": 1},
            {"player_id": 101, "row": 2},
            {"player_id": 102, "row": 3},
            {"player_id": 101, "row": 4},
        )
        scene = build_scene(rows, "groupBy", ("player_id",), rows, "Group players.")
        group_states = [
            tuple((group.label, group.indices) for group in frame.groups)
            for frame in scene.frames[1:]
        ]
        self.assertEqual(
            group_states,
            [
                (("player_id=101", (0,)),),
                (("player_id=101", (0, 1)),),
                (("player_id=101", (0, 1)), ("player_id=102", (2,))),
                (("player_id=101", (0, 1, 3)), ("player_id=102", (2,))),
            ],
        )

    def test_struct_comparison_includes_field_details_and_active_code_highlight(self):
        pipeline = parse_pipeline(
            'result = df.groupBy("team").agg('
            'F.max(F.struct("score", "name")).alias("best"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "red", "score": None, "name": "Zoe"},
                {"team": "red", "score": 1, "name": "Amy"},
                {"team": "red", "score": 1, "name": None},
            ],
        )
        step = result.steps[-1]
        scene = build_scene(
            step.before,
            step.operation,
            {
                "aggregates": pipeline.operations[-1].arguments,
                "group_columns": pipeline.operations[0].arguments,
            },
            step.after,
            step.explanation,
        )
        compared = [
            frame for frame in scene.frames if frame.phase == "Comparing structs"
        ][2].struct_progress
        self.assertEqual(
            [
                (
                    field.column,
                    field.current_value,
                    field.candidate_value,
                    field.comparison,
                )
                for field in compared.field_comparisons
            ],
            [("score", 1, 1, 0), ("name", "Amy", None, -1)],
        )
        comparison_html = _struct_progress_html(compared)
        self.assertIn("Current maximum:", comparison_html)
        self.assertIn("Candidate:", comparison_html)
        self.assertIn("score", comparison_html)
        self.assertIn("name", comparison_html)
        self.assertIn("Selected maximum:", comparison_html)

        code_html = _operation_code_html(
            tuple(operation.source_code or operation.name for operation in pipeline.operations),
            active_index=1,
        )
        self.assertIn("class='visual-code-line active'", code_html)
        self.assertIn("groupBy", code_html)
        self.assertIn("agg", code_html)

    def test_operation_code_renderer_displays_and_escapes_all_operations(self):
        operations = [
            'filter(F.col("score") > 1)',
            'select(\n    F.col("name"),\n    "</code><script>alert(1)</script>"\n)',
        ]
        with patch("pyspark_teacher.renderer.st.html") as render_html:
            render_operation_code(operations, active_index=1)

        rendered = render_html.call_args.args[0]
        self.assertIn('filter(F.col(&quot;score&quot;) &gt; 1)', rendered)
        self.assertIn(
            '&quot;&lt;/code&gt;&lt;script&gt;alert(1)&lt;/script&gt;&quot;',
            rendered,
        )
        self.assertIn('select(\n    F.col(&quot;name&quot;),', rendered)
        self.assertEqual(rendered.count("class='visual-code-line active'"), 1)
        self.assertIn("class='visual-code-line active'", rendered)

    def test_player_fragment_only_schedules_refresh_while_playing(self):
        self.assertIsNone(_player_refresh_interval(
            {"signature": "current", "playing": False}, "current"
        ))
        self.assertIsNone(_player_refresh_interval(
            {"signature": "other", "playing": True}, "current"
        ))
        self.assertEqual(
            _player_refresh_interval(
                {"signature": "current", "playing": True}, "current"
            ),
            0.2,
        )

    def test_dim_player_dataframe_pipeline_builds_actual_operation_scenes(self):
        pipeline = parse_pipeline(
            '''result = (
                dim_player_df.filter(F.col("games") > 0)
                  .groupBy("team")
                  .agg(
                      F.collect_set("player_name").alias("players"),
                      F.collect_list("player_name").alias("appearances"),
                      F.max(F.struct("points", "player_name")).alias("leader"),
                  )
                  .select(
                      "team",
                      F.array_sort("players").alias("players"),
                      "appearances",
                      "leader",
                  )
            )'''
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "red", "player_name": "Ari", "points": 8, "games": 2},
                {"team": "red", "player_name": "Bo", "points": 12, "games": 3},
                {"team": "red", "player_name": "Ari", "points": 15, "games": 1},
                {"team": "blue", "player_name": "Cy", "points": 9, "games": 0},
            ],
        )
        scenes = _build_scenes(result, pipeline)
        self.assertEqual(
            [scene.operation for scene in scenes],
            ["filter", "groupBy", "agg", "select"],
        )
        self.assertTrue(all(scene.frames for scene in scenes))
        self.assertEqual(scenes[0].input_dataframe, result.steps[0].before)
        self.assertEqual(scenes[0].output_dataframe, result.steps[0].after)
        self.assertTrue(any(frame.phase == "Duplicate removed" for frame in scenes[2].frames))
        self.assertTrue(any(frame.phase == "Comparing structs" for frame in scenes[2].frames))
        self.assertTrue(any(frame.phase == "Sorting array elements" for frame in scenes[3].frames))

    def test_filter_scene_marks_kept_and_discarded_source_rows(self):
        pipeline = parse_pipeline('result = df.filter(F.col("score") >= 4)')
        result = execute_pipeline(
            pipeline,
            [{"score": 2}, {"score": 4}, {"score": 7}],
        )
        step = result.steps[0]
        scene = build_scene(
            step.before, step.operation, pipeline.operations[0].arguments, step.after, step.explanation
        )
        discarded = next(frame for frame in scene.frames if frame.phase == "Discarded")
        matching = [frame for frame in scene.frames if frame.phase == "Matches"]
        self.assertEqual(discarded.discarded_input, (0,))
        self.assertEqual([frame.output_indices for frame in matching], [(0,), (1,)])

    def test_group_and_aggregate_scenes_animate_actual_groups_and_duplicates(self):
        pipeline = parse_pipeline(
            'result = df.groupBy("team").agg('
            'F.collect_set("item").alias("unique"),'
            'F.collect_list("item").alias("all_items"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "red", "item": "pear"},
                {"team": "red", "item": "pear"},
                {"team": "blue", "item": "plum"},
            ],
        )
        group_step, aggregate_step = result.steps
        group_scene = build_scene(
            group_step.before,
            group_step.operation,
            pipeline.operations[0].arguments,
            group_step.after,
            group_step.explanation,
        )
        red_assignment = next(
            frame for frame in group_scene.frames
            if frame.highlighted_input == (1,)
        )
        self.assertEqual(red_assignment.groups[0].label, "team='red'")
        self.assertEqual(red_assignment.groups[0].indices, (0, 1))

        aggregate_scene = build_scene(
            aggregate_step.before,
            aggregate_step.operation,
            {
                "aggregates": pipeline.operations[1].arguments,
                "group_columns": pipeline.operations[0].arguments,
            },
            aggregate_step.after,
            aggregate_step.explanation,
        )
        dedupe_frame = next(
            frame for frame in aggregate_scene.frames if frame.phase == "Duplicate removed"
        )
        self.assertEqual(dedupe_frame.duplicate_input, (1,))
        collect_frame = next(
            frame for frame in aggregate_scene.frames
            if frame.phase == "Duplicate retained"
        )
        self.assertEqual(collect_frame.input_indices, (1,))
        self.assertEqual(collect_frame.array_progress.placed_count, 2)
        self.assertEqual(aggregate_scene.output_dataframe[0]["all_items"], ["pear", "pear"])

    def test_collect_set_progress_removes_duplicates_and_shows_actual_result(self):
        pipeline = parse_pipeline(
            'result = df.groupBy("team").agg('
            'F.collect_set("item").alias("items"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "red", "item": "pear"},
                {"team": "red", "item": "pear"},
                {"team": "red", "item": "apple"},
            ],
        )
        step = result.steps[-1]
        scene = build_scene(
            step.before,
            step.operation,
            {
                "aggregates": pipeline.operations[-1].arguments,
                "group_columns": pipeline.operations[0].arguments,
            },
            step.after,
            step.explanation,
        )
        duplicate = next(frame for frame in scene.frames if frame.phase == "Duplicate removed")
        self.assertEqual(duplicate.array_progress.output_values, ("pear",))
        self.assertEqual(duplicate.array_progress.placed_count, 1)
        final = next(frame for frame in scene.frames if frame.phase == "Collected array")
        self.assertEqual(final.generated_output, (0,))
        self.assertEqual(final.array_progress.output_values, ("pear", "apple"))

    def test_sorted_collect_set_shows_unsorted_collection_before_sorted_output(self):
        pipeline = parse_pipeline(
            'result = df.groupBy("team").agg('
            'F.array_sort(F.collect_set("item")).alias("items"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "red", "item": "pear"},
                {"team": "red", "item": "apple"},
                {"team": "red", "item": "pear"},
            ],
        )
        step = result.steps[-1]
        scene = build_scene(
            step.before,
            step.operation,
            {
                "aggregates": pipeline.operations[-1].arguments,
                "group_columns": pipeline.operations[0].arguments,
            },
            step.after,
            step.explanation,
        )
        collecting = [
            frame for frame in scene.frames
            if frame.array_progress is not None and frame.array_progress.mode == "collect"
        ]
        self.assertEqual(collecting[0].array_progress.output_values, ("pear",))
        self.assertEqual(collecting[1].array_progress.output_values, ("pear", "apple"))
        sorting = [
            frame for frame in scene.frames
            if frame.phase == "Sorting array elements"
        ]
        self.assertEqual(sorting[-1].array_progress.input_values, ("pear", "apple"))
        self.assertEqual(sorting[-1].array_progress.output_values, ("apple", "pear"))
        self.assertEqual(result.rows[0]["items"], ["apple", "pear"])

    def test_max_struct_scene_uses_lexicographic_spark_null_ordering(self):
        pipeline = parse_pipeline(
            'result = df.groupBy("team").agg('
            'F.max(F.struct("score", "name")).alias("best"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "red", "score": None, "name": "Zoe"},
                {"team": "red", "score": 1, "name": "Amy"},
                {"team": "red", "score": 1, "name": None},
            ],
        )
        step = result.steps[-1]
        scene = build_scene(
            step.before,
            step.operation,
            {
                "aggregates": pipeline.operations[-1].arguments,
                "group_columns": pipeline.operations[0].arguments,
            },
            step.after,
            step.explanation,
        )
        comparisons = [
            frame for frame in scene.frames if frame.phase == "Comparing structs"
        ]
        self.assertEqual(comparisons[1].struct_progress.comparison, 1)
        self.assertEqual(comparisons[2].struct_progress.comparison, -1)
        self.assertEqual(comparisons[2].struct_progress.selected_index, 1)
        selected = next(
            frame for frame in scene.frames if frame.phase == "Selected maximum struct"
        )
        self.assertEqual(selected.generated_output, (0,))
        self.assertEqual(scene.output_dataframe[0]["best"], {"score": 1, "name": "Amy"})

    def test_array_sort_scene_uses_source_and_result_elements(self):
        pipeline = parse_pipeline(
            'result = df.select(F.array_sort("values").alias("sorted"))'
        )
        result = execute_pipeline(pipeline, [{"values": [3, 1, 2]}])
        step = result.steps[0]
        scene = build_scene(
            step.before, step.operation, pipeline.operations[0].arguments, step.after, step.explanation
        )
        progress = scene.frames[-1].array_progress
        self.assertEqual(progress.input_values, (3, 1, 2))
        self.assertEqual(progress.output_values, (1, 2, 3))
        self.assertEqual(progress.placed_count, 3)

        with_column = parse_pipeline(
            'result = df.withColumn("sorted", F.array_sort("values"))'
        )
        with_column_result = execute_pipeline(with_column, [{"values": [2, 1]}])
        step = with_column_result.steps[0]
        with_column_scene = build_scene(
            step.before, step.operation, with_column.operations[0].arguments,
            step.after, step.explanation,
        )
        self.assertEqual(with_column_scene.frames[-1].array_progress.output_values, (1, 2))

    def test_with_column_scene_pairs_existing_and_updated_records(self):
        pipeline = parse_pipeline(
            'result = df.withColumn("next", F.col("value") + F.lit(1))'
        )
        result = execute_pipeline(pipeline, [{"value": 2}, {"value": 5}])
        step = result.steps[0]
        scene = build_scene(
            step.before, step.operation, pipeline.operations[0].arguments, step.after, step.explanation
        )
        self.assertEqual(scene.frames[-1].highlighted_input, (1,))
        self.assertEqual(scene.frames[-1].output_indices, (1,))
        self.assertEqual(scene.output_dataframe[1]["next"], 6)

    def test_join_and_window_scenes_keep_actual_output_rows(self):
        join_pipeline = parse_pipeline('result = df.join(df2, on="id", how="left")')
        joined = execute_pipeline(
            join_pipeline,
            [{"id": 1, "left": "a"}, {"id": 2, "left": "b"}],
            {"df2": [{"id": 1, "right": "x"}]},
        )
        join_step = joined.steps[0]
        join_scene = build_scene(
            join_step.before,
            join_step.operation,
            join_step.parameters,
            join_step.after,
            join_step.explanation,
        )
        matched_frame = next(frame for frame in join_scene.frames if frame.phase == "Key match")
        self.assertEqual(matched_frame.right_indices, (0,))
        self.assertEqual(join_scene.output_dataframe[0]["right"], "x")

        duplicate_join = execute_pipeline(
            join_pipeline,
            [{"id": 1, "left": "a"}, {"id": 1, "left": "b"}],
            {"df2": [{"id": 1, "right": "x"}]},
        )
        duplicate_scene = build_scene(
            duplicate_join.steps[0].before,
            "join",
            duplicate_join.steps[0].parameters,
            duplicate_join.steps[0].after,
            duplicate_join.steps[0].explanation,
        )
        left_rows = [frame for frame in duplicate_scene.frames if frame.phase == "Key match"]
        self.assertEqual([frame.output_indices for frame in left_rows], [(0,), (1,)])

        window_pipeline = parse_pipeline(
            'result = df.withColumn("position", '
            'F.row_number().over(Window.partitionBy("team").orderBy("score")))'
        )
        window_result = execute_pipeline(
            window_pipeline,
            [{"team": "a", "score": 3}, {"team": "a", "score": 1}],
        )
        window_step = window_result.steps[0]
        window_scene = build_scene(
            window_step.before,
            window_step.operation,
            window_pipeline.operations[0].arguments,
            window_step.after,
            window_step.explanation,
        )
        first_row_frame = next(
            frame for frame in window_scene.frames
            if frame.highlighted_input == (1,)
        )
        self.assertEqual(first_row_frame.output_indices, (1,))
        self.assertEqual(window_scene.output_dataframe[1]["position"], 1)

    def test_parser_retains_exact_operation_source_for_highlighting(self):
        pipeline = parse_pipeline(
            'result = df.filter(F.col("score") > 1).withColumn("next", F.col("score") + 1)'
        )
        self.assertEqual(
            [operation.source_code for operation in pipeline.operations],
            ['filter(F.col("score") > 1)', 'withColumn("next", F.col("score") + 1)'],
        )

    def test_select_sort_and_action_operations_each_have_scenes(self):
        examples = (
            ('result = df.select("value")', [{"value": 2}]),
            ('result = df.orderBy("value")', [{"value": 2}, {"value": 1}]),
            ('result = df.count()', [{"value": 2}]),
        )
        for code, rows in examples:
            with self.subTest(code=code):
                pipeline = parse_pipeline(code)
                result = execute_pipeline(pipeline, rows)
                step = result.steps[0]
                scene = build_scene(
                    step.before,
                    step.operation,
                    step.parameters,
                    step.after,
                    step.explanation,
                )
                self.assertTrue(scene.frames)
                self.assertEqual(scene.input_dataframe, step.before)
                self.assertEqual(scene.output_dataframe, step.after)

    def test_group_collect_set_array_sort_and_max_struct(self):
        pipeline = parse_pipeline(
            '''result = (
                df.groupBy("team")
                  .agg(
                      F.collect_set("name").alias("names"),
                      F.max(F.struct("score", "name")).alias("best"),
                  )
                  .select("team", F.array_sort("names").alias("names"), "best")
            )'''
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "red", "name": "Zoe", "score": 3},
                {"team": "red", "name": "Amy", "score": 9},
                {"team": "red", "name": "Zoe", "score": 4},
                {"team": "blue", "name": "Bo", "score": 5},
            ],
        )
        self.assertEqual(
            list(result.rows),
            [
                {"team": "red", "names": ["Amy", "Zoe"], "best": {"score": 9, "name": "Amy"}},
                {"team": "blue", "names": ["Bo"], "best": {"score": 5, "name": "Bo"}},
            ],
        )
        self.assertEqual([step.operation for step in result.steps], ["groupBy", "agg", "select"])

    def test_dim_player_benchmark_semantics_and_animation(self):
        pipeline = parse_pipeline(
            '''result = (
                df.groupBy("player_id")
                  .agg(
                      F.array_sort(F.collect_set("player_name")).alias("unique_names"),
                      F.max(
                          F.struct(
                              F.length("player_name"),
                              "player_name",
                          )
                      ).alias("longest"),
                  )
                  .select(
                      F.col("player_id").alias("id"),
                      F.col("unique_names").alias("player_names"),
                      F.col("longest").alias("longest_player"),
                  )
            )'''
        )
        input_rows = [
            {"player_id": 1, "player_name": "Amy"},
            {"player_id": 1, "player_name": "Zoe"},
            {"player_id": 1, "player_name": "Zoe"},
            {"player_id": 1, "player_name": "Li"},
            {"player_id": 1, "player_name": None},
            {"player_id": 2, "player_name": "Eve"},
            {"player_id": 2, "player_name": "Max"},
            {"player_id": 2, "player_name": "Ray"},
            {"player_id": 2, "player_name": None},
            {"player_id": None, "player_name": "Kai"},
            {"player_id": None, "player_name": "Uma"},
            {"player_id": None, "player_name": "Kai"},
            {"player_id": None, "player_name": None},
            {"player_id": 3, "player_name": None},
        ]
        result = execute_pipeline(pipeline, input_rows)
        expected = {
            1: {
                "id": 1,
                "player_names": ["Amy", "Li", "Zoe"],
                "longest_player": {
                    "length(player_name)": 3,
                    "player_name": "Zoe",
                },
            },
            2: {
                "id": 2,
                "player_names": ["Eve", "Max", "Ray"],
                "longest_player": {
                    "length(player_name)": 3,
                    "player_name": "Ray",
                },
            },
            None: {
                "id": None,
                "player_names": ["Kai", "Uma"],
                "longest_player": {
                    "length(player_name)": 3,
                    "player_name": "Uma",
                },
            },
            3: {
                "id": 3,
                "player_names": [],
                "longest_player": {
                    "length(player_name)": None,
                    "player_name": None,
                },
            },
        }
        self.assertEqual({row["id"]: row for row in result.rows}, expected)

        scenes = _build_scenes(result, pipeline)
        self.assertEqual(
            [scene.operation for scene in scenes],
            ["groupBy", "agg", "select"],
        )
        group_scene, aggregate_scene, select_scene = scenes
        self.assertEqual(group_scene.frames[-1].groups[-1].label, "player_id=3")
        null_id_assignment = next(
            frame for frame in group_scene.frames
            if frame.highlighted_input == (12,)
        )
        self.assertIn(
            ("player_id=None", (9, 10, 11, 12)),
            tuple((group.label, group.indices) for group in null_id_assignment.groups),
        )
        self.assertTrue(
            any(frame.phase == "Duplicate removed" for frame in aggregate_scene.frames)
        )
        null_frames = [
            frame for frame in aggregate_scene.frames if frame.phase == "Null ignored"
        ]
        self.assertGreaterEqual(len(null_frames), 4)
        self.assertTrue(
            all(frame.highlighted_input and not frame.output_indices for frame in null_frames)
        )
        sorted_frames = [
            frame for frame in aggregate_scene.frames
            if frame.phase == "Sorting array elements"
        ]
        self.assertTrue(sorted_frames)
        self.assertEqual(sorted_frames[0].array_progress.output_values, ("Amy", "Li", "Zoe"))

        struct_comparisons = [
            frame for frame in aggregate_scene.frames
            if frame.phase == "Comparing structs"
        ]
        zoe_tie_break = next(
            frame for frame in struct_comparisons
            if frame.struct_progress.candidate_values == (3, "Zoe")
        )
        self.assertEqual(
            tuple(field.column for field in zoe_tie_break.struct_progress.field_comparisons),
            ("length(player_name)", "player_name"),
        )
        self.assertEqual(
            tuple(field.comparison for field in zoe_tie_break.struct_progress.field_comparisons),
            (0, 1),
        )
        null_struct_candidate = next(
            frame for frame in struct_comparisons
            if frame.struct_progress.candidate_values == (None, None)
        )
        self.assertEqual(
            null_struct_candidate.struct_progress.field_comparisons[0].comparison,
            -1,
        )
        winners = [
            frame for frame in aggregate_scene.frames
            if frame.phase == "Selected maximum struct"
        ]
        self.assertEqual(len(winners), 4)
        self.assertTrue(all(frame.generated_output for frame in winners))
        self.assertEqual(select_scene.output_dataframe, result.rows)
        self.assertEqual(select_scene.frames[-1].phase, "Selected DataFrame")
        self.assertEqual(select_scene.frames[-1].highlighted_output, (0, 1, 2, 3))

        rendered_scenes = AppTest.from_function(
            _render_scenes_in_streamlit,
            args=(scenes,),
            default_timeout=30,
        ).run()
        self.assertEqual(rendered_scenes.exception, [])

        sort_pipeline = parse_pipeline(
            'result = df.select(F.array_sort("names").alias("names"))'
        )
        sorted_result = execute_pipeline(
            sort_pipeline,
            [{"names": ["Zoe", None, "Amy", None]}],
        )
        self.assertEqual(sorted_result.rows[0]["names"], ["Amy", "Zoe", None, None])

    def test_filter_string_and_column_expression(self):
        pipeline = parse_pipeline(
            'result = df.filter("score >= 4 and team != \'blue\'").select("team")'
        )
        result = execute_pipeline(
            pipeline,
            [{"team": "red", "score": 4}, {"team": "blue", "score": 7}, {"team": "red", "score": 2}],
        )
        self.assertEqual(list(result.rows), [{"team": "red"}])

    def test_sql_in_with_null_preserves_unknown_filter_semantics(self):
        pipeline = parse_pipeline('result = df.filter("value not in [1, None]")')
        result = execute_pipeline(
            pipeline,
            [{"value": 1}, {"value": 2}, {"value": None}],
        )
        self.assertEqual(result.rows, ())

    def test_column_isin_null_checks_and_between(self):
        pipeline = parse_pipeline(
            'result = df.filter(F.col("value").isNotNull())'
            '.filter(F.col("value").between(2, 4))'
            '.filter(F.col("value").isin(2, 4))'
        )
        result = execute_pipeline(
            pipeline,
            [{"value": None}, {"value": 1}, {"value": 2}, {"value": 3}, {"value": 4}],
        )
        self.assertEqual(result.rows, ({"value": 2}, {"value": 4}))

    def test_basic_aggregation_and_where_alias(self):
        pipeline = parse_pipeline(
            'result = df.where(F.col("amount") > 0).groupBy("kind").agg('
            'F.sum("amount").alias("total"), F.max(F.col("amount")).alias("peak"))'
        )
        result = execute_pipeline(
            pipeline,
            [{"kind": "a", "amount": 2}, {"kind": "a", "amount": 3}, {"kind": "b", "amount": -1}],
        )
        self.assertEqual(list(result.rows), [{"kind": "a", "total": 5, "peak": 3}])

    def test_rejects_unrecognized_transformation(self):
        with self.assertRaisesRegex(PipelineError, "Unsupported dataframe transformation: sample"):
            parse_pipeline('result = df.sample(0.5).select("name")')
        with self.assertRaisesRegex(PipelineError, "Unsupported dataframe transformation: dropDuplicates"):
            parse_pipeline("result = df.dropDuplicates()")

    def test_never_accepts_arbitrary_filter_code(self):
        with self.assertRaises(PipelineError):
            parse_pipeline('result = df.filter(__import__("os").system("echo unsafe"))')

    def test_select_with_column_and_null_filter_semantics(self):
        pipeline = parse_pipeline(
            'result = df.filter(F.col("amount") > 0)'
            '.withColumn("next", F.col("amount") + F.lit(1))'
            '.select("name", F.col("next").alias("value"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"name": "a", "amount": 2},
                {"name": "b", "amount": None},
                {"name": "c", "amount": -1},
            ],
        )
        self.assertEqual(list(result.rows), [{"name": "a", "value": 3}])
        self.assertEqual(
            [step.operation for step in result.steps],
            ["filter", "withColumn", "select"],
        )

    def test_missing_columns_are_reported_even_after_filter_removes_all_rows(self):
        pipeline = parse_pipeline('result = df.filter("score > 100").orderBy("missing")')
        with self.assertRaisesRegex(ValueError, "Missing input column: missing"):
            execute_pipeline(pipeline, [{"score": 1}])

    def test_chains_across_dataframe_variable_assignments(self):
        pipeline = parse_pipeline(
            'df = spark.read.csv("data.csv")\n'
            'filtered = df.where(F.col("value") > 1)\n'
            'result = filtered.select("value")'
        )
        self.assertEqual(pipeline.source_name, "df")
        self.assertEqual([operation.name for operation in pipeline.operations], ["filter", "select"])
        self.assertEqual(
            list(execute_pipeline(pipeline, [{"value": 1}, {"value": 2}]).rows),
            [{"value": 2}],
        )

    def test_collect_list_set_count_and_null_aggregation(self):
        pipeline = parse_pipeline(
            'result = df.groupBy("team").agg('
            'F.collect_list("value").alias("values"),'
            'F.collect_set("value").alias("unique"),'
            'F.count("*").alias("rows"),'
            'F.count("value").alias("non_null"),'
            'F.sum("value").alias("total"),'
            'F.min("value").alias("minimum"),'
            'F.max("value").alias("maximum"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "a", "value": 2},
                {"team": "a", "value": 2},
                {"team": "a", "value": None},
                {"team": "b", "value": None},
            ],
        )
        self.assertEqual(
            list(result.rows),
            [
                {
                    "team": "a", "values": [2, 2], "unique": [2], "rows": 3,
                    "non_null": 2, "total": 4, "minimum": 2, "maximum": 2,
                },
                {
                    "team": "b", "values": [], "unique": [], "rows": 1,
                    "non_null": 0, "total": None, "minimum": None, "maximum": None,
                },
            ],
        )

    def test_array_sort_can_wrap_collect_aggregates(self):
        pipeline = parse_pipeline(
            'result = df.groupBy("team").agg('
            'F.array_sort(F.collect_set("name")).alias("unique_names"),'
            'F.array_sort(F.collect_list("name")).alias("all_names"))'
        )
        result = execute_pipeline(
            pipeline,
            [
                {"team": "a", "name": "Zoe"},
                {"team": "a", "name": "Ada"},
                {"team": "a", "name": "Zoe"},
            ],
        )
        self.assertEqual(
            list(result.rows),
            [{"team": "a", "unique_names": ["Ada", "Zoe"], "all_names": ["Ada", "Zoe", "Zoe"]}],
        )

    def test_join_null_keys_duplicates_and_order_by_nulls(self):
        pipeline = parse_pipeline(
            'result = df.join(df2, on="id", how="left")'
            '.orderBy(F.desc("score"))'
        )
        result = execute_pipeline(
            pipeline,
            [{"id": 1, "score": 2}, {"id": None, "score": 9}, {"id": 2, "score": None}],
            {"df2": [{"id": 1, "score": 4}, {"id": 1, "score": 5}, {"id": None, "score": 7}]},
        )
        self.assertEqual(
            list(result.rows),
            [
                {"id": None, "score": 9, "score_right": None},
                {"id": 1, "score": 2, "score_right": 4},
                {"id": 1, "score": 2, "score_right": 5},
                {"id": 2, "score": None, "score_right": None},
            ],
        )
        self.assertTrue(result.order_sensitive)
        join_step = result.steps[0]
        self.assertEqual(join_step.operation, "join")
        self.assertEqual(len(join_step.input_dataframe), 3)
        self.assertEqual(join_step.resulting_dataframe, join_step.after)
        self.assertEqual(len(result.history[0]["operation_parameters"]["right_dataframe"]), 3)

    def test_window_functions_and_structured_history(self):
        pipeline = parse_pipeline(
            'result = df.withColumn('
            '"row_num", F.row_number().over(Window.partitionBy("team").orderBy(F.col("score"))))'
            '.withColumn("previous", F.lag("score").over('
            'Window.partitionBy("team").orderBy(F.col("score"))))'
        )
        result = execute_pipeline(
            pipeline,
            [{"team": "a", "score": 4}, {"team": "a", "score": 1}, {"team": "b", "score": 8}],
        )
        self.assertEqual(
            list(result.rows),
            [
                {"team": "a", "score": 4, "row_num": 2, "previous": 1},
                {"team": "a", "score": 1, "row_num": 1, "previous": None},
                {"team": "b", "score": 8, "row_num": 1, "previous": None},
            ],
        )
        self.assertEqual(len(result.history), 2)
        self.assertEqual(result.history[0]["operation_name"], "withColumn")
        self.assertEqual(result.history[0]["operation_parameters"][0], "row_num")
        self.assertTrue(pipeline.column_expressions)

    def test_dataframe_actions_are_classified_and_reported(self):
        pipeline = parse_pipeline('result = df.filter("score > 1").count()')
        self.assertEqual([operation.category for operation in pipeline.operations], ["transformation", "action"])
        self.assertEqual(pipeline.actions[0].name, "count")
        result = execute_pipeline(pipeline, [{"score": 1}, {"score": 2}, {"score": 3}])
        self.assertEqual(result.actions, ({"action": "count", "result": 2},))
        self.assertEqual(len(result.rows), 2)

    def test_grouped_count_and_window_rank_default_range_frame(self):
        grouped = parse_pipeline('result = df.groupBy("team").count()')
        counts = execute_pipeline(
            grouped,
            [{"team": "a"}, {"team": "a"}, {"team": "b"}],
        )
        self.assertEqual(list(counts.rows), [{"team": "a", "count": 2}, {"team": "b", "count": 1}])
        self.assertEqual(grouped.operations[-1].category, "aggregation")

        windowed = parse_pipeline(
            'result = df.select('
            '"score",'
            'F.rank().over(Window.orderBy("score")).alias("rank"),'
            'F.dense_rank().over(Window.orderBy("score")).alias("dense"),'
            'F.sum("score").over(Window.orderBy("score")).alias("running_total"))'
        )
        result = execute_pipeline(
            windowed,
            [{"score": 1}, {"score": 2}, {"score": 2}, {"score": 4}],
        )
        self.assertEqual(
            list(result.rows),
            [
                {"score": 1, "rank": 1, "dense": 1, "running_total": 1},
                {"score": 2, "rank": 2, "dense": 2, "running_total": 5},
                {"score": 2, "rank": 2, "dense": 2, "running_total": 5},
                {"score": 4, "rank": 4, "dense": 3, "running_total": 9},
            ],
        )

    def test_global_aggregation_and_full_join(self):
        pipeline = parse_pipeline('result = df.agg(F.count("*").alias("rows"), F.sum("value"))')
        aggregated = execute_pipeline(pipeline, [{"value": 2}, {"value": None}])
        self.assertEqual(list(aggregated.rows), [{"rows": 2, "sum_value": 2}])

        joined = execute_pipeline(
            parse_pipeline('result = df.join(df2, on="id", how="full")'),
            [{"id": 1, "left": "a"}],
            {"df2": [{"id": 2, "right": "b"}]},
        )
        self.assertEqual(
            list(joined.rows),
            [
                {"id": 1, "left": "a", "right": None},
                {"id": 2, "left": None, "right": "b"},
            ],
        )


class CsvTests(unittest.TestCase):
    def test_reads_csv_and_infers_simple_types(self):
        rows = read_csv("name,count,active,note\nAda,3,true,\n")
        self.assertEqual(rows, [{"name": "Ada", "count": 3, "active": True, "note": None}])
        self.assertEqual(parse_value(" 2.5 "), 2.5)
        self.assertEqual(parse_value('["a", "b"]'), ["a", "b"])
        self.assertEqual(parse_value('{"score": 4}'), {"score": 4})

    def test_requires_named_header_and_data(self):
        for text in ("", "name,value\n", ",value\n1,2\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_csv(text)

    def test_empty_expected_output_and_csv_array_round_trip(self):
        empty = read_csv("name,value\n", allow_empty=True)
        self.assertEqual(empty, [])
        rows = [{"name": "Ada", "values": ["a", "b"], "details": {"score": 4}}]
        self.assertEqual(read_csv(rows_to_csv(rows)), rows)


if __name__ == "__main__":
    unittest.main()
