import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_agent.transfer_demo import demo
from skill_transfer.engine import Library, Project, Skill, optimize, select


class SkillTransferTests(unittest.TestCase):
    def test_transfer_finds_held_out_product_evidence_with_equal_queries(self):
        with TemporaryDirectory() as folder:
            report = demo(Path(__file__).resolve().parents[1], Path(folder))
        held_out = report["product_held_out"]
        self.assertEqual(report["skill"]["origin"], "EvidenceRAG")
        self.assertEqual(held_out["default"]["score"], 0)
        self.assertEqual(held_out["transferred"]["score"], 1)
        for trial in held_out.values():
            self.assertEqual(len(trial["tasks"][0]["queries"]), 2)

    def test_validation_ties_do_not_publish_or_activate(self):
        train = [{"id": "train"}]
        validation = [{"id": "validation"}]
        project = Project("target", "task", set(), lambda task, skill: {},
                          lambda task, result: 0.0)
        seed = Skill("seed", "task", (), "source", "Old strategy")
        with TemporaryDirectory() as folder:
            library = Library(Path(folder))
            library.publish(seed)
            library.publish(Skill("incompatible", "task", ("missing",), "source", "Other strategy"))
            payloads = []
            def propose(payload):
                payloads.append(payload)
                return {"old": seed.markdown, "new": "New strategy"}

            trained = optimize(project, library, seed, train, validation, propose, steps=1)
            picked, report = select(project, library, validation)
        self.assertIsNone(trained["published"])
        self.assertFalse(trained["history"][0]["accepted"])
        self.assertEqual(payloads[0]["train"][0]["task"], "train")
        self.assertIsNone(picked)
        self.assertEqual([trial["id"] for trial in report["candidates"]], ["seed"])
