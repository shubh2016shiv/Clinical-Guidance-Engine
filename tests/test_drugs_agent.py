import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from pymilvus import FunctionType

from src.adapters.milvus_search import MilvusSearchCollectionError
from src.drugs_agent import (
    DrugAgent,
    DrugClassifier,
    DrugSearcher,
    verify_drug_collection_ready_for_search,
)
from src.drugs_agent.milvus_drug_search import build_drug_embedding_query_text
from src.drugs_agent.retrieved_drug_formatter import MAX_DRUG_ROWS
from src.prompts.drug_classification_system_prompt import DRUG_CLASSIFICATION_SYSTEM_PROMPT

OUTPUT_FIELDS = ["drug_name", "drug_class"]


def schema(*, bm25=True):
    functions = []
    if bm25:
        functions.append({"type": FunctionType.BM25, "output_field_names": ["drug_name_sparse"]})
    return {"functions": functions}


def provider(count=1, *, bm25=True):
    mock = MagicMock()
    mock.collection_name = "pharmaceutical_drugs"
    mock.settings.keyword_field_name = "drug_name_sparse"
    mock.connect = AsyncMock()
    mock.check_collection = AsyncMock()
    mock.count_records = AsyncMock(return_value=count)
    mock.load_and_describe_collection = AsyncMock(return_value=schema(bm25=bm25))
    return mock


class VerifyDrugCollectionReadyForSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_the_row_count_when_data_is_present(self) -> None:
        self.assertEqual(await verify_drug_collection_ready_for_search(provider(6279)), 6279)

    async def test_an_empty_collection_raises_and_names_the_ingestion_script(self) -> None:
        with self.assertRaisesRegex(MilvusSearchCollectionError, "empty.*drug_ingestion_pipeline"):
            await verify_drug_collection_ready_for_search(provider(0))

    async def test_a_failed_collection_check_stops_before_counting(self) -> None:
        mock = provider(10)
        mock.check_collection.side_effect = MilvusSearchCollectionError("dimension mismatch")

        with self.assertRaises(MilvusSearchCollectionError):
            await verify_drug_collection_ready_for_search(mock)

        mock.count_records.assert_not_awaited()

    async def test_a_collection_built_before_hybrid_search_asks_for_re_ingestion(self) -> None:
        mock = provider(6279, bm25=False)

        with self.assertRaisesRegex(MilvusSearchCollectionError, "no BM25 field.*Re-run"):
            await verify_drug_collection_ready_for_search(mock)

        mock.count_records.assert_not_awaited()


class QueryTextTests(unittest.TestCase):
    def test_labels_match_the_ingested_search_text(self) -> None:
        self.assertEqual(
            build_drug_embedding_query_text("metformin", "antidiabetic"),
            "Drug: metformin | Class: antidiabetic",
        )

    def test_a_single_part_has_no_dangling_separator(self) -> None:
        self.assertEqual(build_drug_embedding_query_text("metformin", None), "Drug: metformin")
        self.assertEqual(
            build_drug_embedding_query_text(None, "antidiabetic"), "Class: antidiabetic"
        )

    def test_blank_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_drug_embedding_query_text("  ", None)
        with self.assertRaises(ValueError):
            build_drug_embedding_query_text(None, None)


def searcher():
    mock = MagicMock()
    mock.search_by_meaning = AsyncMock(return_value=["meaning only"])
    mock.search_by_meaning_and_keyword = AsyncMock(return_value=["combined"])
    return DrugSearcher(mock, rrf_rank_constant=42), mock


class DrugSearcherTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_name_is_searched_by_meaning_and_keyword(self) -> None:
        drug_searcher, mock = searcher()

        results = await drug_searcher.search_drug_records(
            drug_name=" metformin ", drug_class="antidiabetic"
        )

        self.assertEqual(results, ["combined"])
        mock.search_by_meaning_and_keyword.assert_awaited_once_with(
            "Drug: metformin | Class: antidiabetic",
            "metformin",
            max_results=None,
            rrf_rank_constant=42,
        )
        mock.search_by_meaning.assert_not_awaited()

    async def test_a_class_alone_is_searched_by_meaning(self) -> None:
        drug_searcher, mock = searcher()

        results = await drug_searcher.search_drug_records(
            drug_class="antidiabetic", max_drug_results=5
        )

        self.assertEqual(results, ["meaning only"])
        mock.search_by_meaning.assert_awaited_once_with("Class: antidiabetic", max_results=5)
        mock.search_by_meaning_and_keyword.assert_not_awaited()

    async def test_nothing_to_search_for_is_rejected(self) -> None:
        drug_searcher, _ = searcher()

        with self.assertRaises(ValueError):
            await drug_searcher.search_drug_records()


class DrugClassifierTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_chat_completions_with_a_strict_classification_schema(self) -> None:
        chat_provider = MagicMock()
        chat_provider.execute_chat_completion = AsyncMock(
            return_value=SimpleNamespace(
                finish_reason="stop", content=json.dumps({"drug_class": "ACE inhibitors"})
            )
        )
        classifier = DrugClassifier(chat_provider, chat_completion_model_name="test-model")

        drug_class = await classifier.identify_drug_class("lisinopril")

        self.assertEqual(drug_class, "ACE inhibitors")
        messages = chat_provider.execute_chat_completion.call_args.args[0]
        self.assertEqual(messages[0]["content"], DRUG_CLASSIFICATION_SYSTEM_PROMPT)
        self.assertEqual(messages[1], {"role": "user", "content": "lisinopril"})
        options = chat_provider.execute_chat_completion.call_args.kwargs
        self.assertEqual(options["model"], "test-model")
        self.assertTrue(options["response_format"]["json_schema"]["strict"])
        self.assertEqual(
            set(options["response_format"]["json_schema"]["schema"]["properties"]),
            {"drug_class"},
        )

    async def test_unclassified_query_returns_none(self) -> None:
        chat_provider = MagicMock()
        chat_provider.execute_chat_completion = AsyncMock(
            return_value=SimpleNamespace(finish_reason="stop", content='{"drug_class": null}')
        )

        self.assertIsNone(
            await DrugClassifier(
                chat_provider, chat_completion_model_name="test-model"
            ).identify_drug_class("drugs for high blood pressure")
        )

    async def test_incomplete_classification_is_rejected(self) -> None:
        chat_provider = MagicMock()
        chat_provider.execute_chat_completion = AsyncMock(
            return_value=SimpleNamespace(finish_reason="length", content="{")
        )

        with self.assertRaisesRegex(RuntimeError, "ended early: length"):
            await DrugClassifier(
                chat_provider, chat_completion_model_name="test-model"
            ).identify_drug_class("lisinopril")


class DrugAgentRowCapTests(unittest.IsolatedAsyncioTestCase):
    async def _model_input_for(self, row_count: int) -> str:
        async def one_chunk():
            yield "ok"

        records = [
            SimpleNamespace(record_fields={"drug_name": f"drug {n}"}) for n in range(row_count)
        ]
        chat_provider = MagicMock()
        chat_provider.execute_chat_completion = AsyncMock(return_value=one_chunk())
        drug_searcher = MagicMock()
        drug_searcher.search_drug_records = AsyncMock(return_value=records)
        agent = DrugAgent(
            drug_searcher,
            chat_provider,
            chat_completion_model_name="test-model",
            drug_classifier=MagicMock(identify_drug_class=AsyncMock(return_value=None)),
        )

        async for _ in agent.stream_drug_answer_text(question="q", drug_search_terms=["x"]):
            pass
        return chat_provider.execute_chat_completion.call_args.args[0][1]["content"]

    async def test_a_long_result_is_cut_to_the_cap_with_a_note(self) -> None:
        model_input = await self._model_input_for(MAX_DRUG_ROWS + 5)

        self.assertIn(f"drug {MAX_DRUG_ROWS - 1}", model_input)
        self.assertNotIn(f"drug {MAX_DRUG_ROWS} ", model_input + " ")
        self.assertIn(f"closest {MAX_DRUG_ROWS} of {MAX_DRUG_ROWS + 5}", model_input)

    async def test_a_short_result_is_sent_whole_without_a_note(self) -> None:
        model_input = await self._model_input_for(3)

        self.assertIn("drug 2", model_input)
        self.assertNotIn("NOTE", model_input)


if __name__ == "__main__":
    unittest.main()
