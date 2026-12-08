# Routing classifier corpus

`routing_families.json` contains 50 locally authored synthetic families, ten per category. Each family produces two wording variants. Retrieval examples alternate synthetic attachment presence and include source-dependent requests without attachments. Conceptual architecture prompts remain reasoning cases.

The training command applies seed 42 and partitions whole families within each label. There are 70 training, 10 validation and 20 test rows. The nominal 70/15/15 proposal becomes 70/10/20 due to small groups and integer allocation. Normalized exact duplicates across splits and against the frozen benchmark are rejected. Family identifiers prevent leakage among the generated paraphrases. There is no exhaustive semantic duplicate analysis across independently written stems.

Labels and expected tools are authored fixtures with no independent labelling review. Categories describe the main routing intent. Retrieval requires source evidence and calculation requires deterministic computation. Verification expectation includes all nonroutine categories. The frozen 180-query set is excluded from training and threshold tuning. The model manifest stores both file hashes, split counts and test metrics.
