"""Exercise the Flask API with a scripted provider and a temporary database."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app import create_app
from backend.config import Config
from backend.providers.base import ProviderResponse, ProviderTimeoutError
from scripts.run_benchmark import OfflineProvider


class DemoProvider(OfflineProvider):
    def __init__(self, advanced_model):
        self.advanced_model = advanced_model

    def generate(self, prompt, *, model_name, system_instruction=None, **kwargs):
        query = prompt.lower()
        if prompt.startswith("Evaluate whether the candidate answer"):
            if "verifier timeout" in query:
                raise ProviderTimeoutError("Scripted verifier timeout.")
            text = "FAIL: Incorrect conclusion." if "incorrectly says" in query else "PASS: Checked fixture."
        elif "provider recovery" in query and model_name == self.advanced_model:
            raise ProviderTimeoutError("Scripted generation timeout.")
        elif "compound interest" in query:
            text = "Compound interest: 6152.02. Final amount: 106152.02."
        elif "15% of 2400" in query:
            text = "360"
        elif "average of 10, 20 and 30" in query:
            text = "The average is 20."
        elif "project orion" in query:
            text = "Project Orion launches on 18 May and is led by Ada Chen."
        elif "syllogism" in query and "incorrectly says" in query:
            text = "The syllogism is invalid. Sharing a broader class does not imply the narrower conclusion."
        elif "syllogism" in query:
            text = "The answer incorrectly says the syllogism is valid."
        elif "roots" in query:
            text = "The roots are 0 and 1."
        elif "capital of japan" in query:
            text = "The capital of Japan is Tokyo."
        else:
            text = "Use a local document index, access-controlled retrieval and a budget for external processing."
        return ProviderResponse(text, self.provider_name, model_name, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Run the offline demo API for the React UI.")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        cfg = Config(gemini_api_key="", database_url=f"sqlite:///{Path(directory) / 'demo.db'}")
        app = create_app(cfg, provider_override=DemoProvider(cfg.gemini_advanced_model))
        app.extensions["neuroroute_components"].get("rag_pipeline").prefer_sentence_transformers = False
        if args.serve:
            app.run(host="127.0.0.1", port=args.port, debug=False)
            return
        client = app.test_client()
        health = client.get("/api/health")
        assert health.status_code == 200
        cases = {
            "routine": ("What is the capital of Japan?", []),
            "percentage": ("What is 15% of 2400?", []),
            "average": ("Calculate the average of 10, 20 and 30.", []),
            "interest": ("Calculate compound interest on 100000 at 12% annually, compounded monthly for 6 months. Show the formula.", []),
            "retrieval": ("According to the attached report, when does Project Orion launch and who leads it?",
                          [{"filename": "orion.txt", "content": "Project Orion launches on 18 May. Ada Chen leads it."}]),
            "architecture": ("Design a university document architecture and compare privacy, latency, and cost.", []),
            "syllogism": ("Verify whether this syllogism is valid: all roses are plants, all trees are plants, so all trees are roses.", []),
            "roots": ("Verify the roots of x²=x.", []),
            "provider_recovery": ("Design a provider recovery strategy and compare architectural trade-offs.", []),
            "verifier_timeout": ("Verify that the architecture meets the stated constraints in this verifier timeout test.", []),
            "missing": ("Summarize the attached report.", []),
        }
        results = {}
        for name, (query, attachments) in cases.items():
            response = client.post("/api/query", json={"query": query, "attachments": attachments})
            data = response.get_json()
            results[name] = {
                "http": response.status_code, "route": data["route"], "verification": data["verification"],
                "decision": data["terminal_decision"]["reason_code"], "escalations": data["escalation_count"],
                "answer": data["answer"],
            }
        query, attachments = cases["syllogism"]
        manager = app.extensions["neuroroute_execution_manager"]
        fixed = manager.execute_query(query=query, attachments=attachments, persist=False, allow_adaptation=False)
        adaptive = results["syllogism"]
        assert fixed["status"] == "failed" and fixed["final_error"]["code"] == "no_correct_answer"
        assert adaptive["verification"] == "passed" and "invalid" in adaptive["answer"]
        comparison = {
            "scenario": "Scripted invalid syllogism. Both paths receive the same weak first answer.",
            "fixed": {"status": fixed["status"], "stop": fixed["terminal_decision"]["reason_code"]},
            "adaptive": {"verification": adaptive["verification"], "escalations": adaptive["escalations"]},
        }
        print(json.dumps({"mode": "offline_mock", "health": health.status_code, "cases": results,
                          "scripted_correction_comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
