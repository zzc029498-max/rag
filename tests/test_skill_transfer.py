import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_agent.transfer_demo import demo
from skill_transfer.engine import Library, Project, Skill, optimize, select
from skill_transfer.replay import FailureReplay


class SkillTransferTests(unittest.TestCase):
    def test_failure_replay_keeps_batch_size_and_retires_passed_task(self):
        replay = FailureReplay(1)
        first = [{"id": "near"}, {"id": "far"}]
        fresh = [{"id": "fresh-1"}, {"id": "fresh-2"}]
        self.assertEqual(replay.select(first), (first, []))
        replay.record(first[0], False, 0.5)
        replay.record(first[1], False, 0.0)
        selected, ids = replay.select(fresh)
        self.assertEqual(ids, ["near"])
        self.assertEqual(selected, [fresh[0], first[0]])
        replay.record(first[0], True, 1.0)
        self.assertEqual(replay.select(fresh)[1], ["far"])
        self.assertEqual(replay.select([fresh[0], first[1]])[1], [])
        self.assertEqual(replay.select(fresh[:1]), (fresh[:1], []))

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
