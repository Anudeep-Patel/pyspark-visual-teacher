import unittest

from pyspark_teacher.csv_io import parse_value, read_csv, rows_to_csv
from pyspark_teacher.engine import execute_pipeline
from pyspark_teacher.parser import PipelineError, parse_pipeline


class PipelineTests(unittest.TestCase):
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
