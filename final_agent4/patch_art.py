p = "adapters/text_embedding_logistic.py"
s = open(p, encoding="utf-8").read()

old_feature = """                "feature_method": (
                    "embedding_single" if len(feature_columns) == 1
                    else "embedding_A_AminusB_AxB"),"""
new_feature = """                "feature_method": (
                    "embedding_single" if len(feature_columns) == 1
                    else ("embedding_AminusB" if pair_form == "diff"
                          else "embedding_A_AminusB_AxB")),
                "pair_form": pair_form,"""
assert s.count(old_feature) == 1, s.count(old_feature)
s = s.replace(old_feature, new_feature)

old_cfg = """            "feature_method": (
                "embedding_single" if len(feature_columns) == 1
                else "embedding_A_AminusB_AxB"),
            "classifier": "LogisticRegression","""
new_cfg = """            "feature_method": (
                "embedding_single" if len(feature_columns) == 1
                else ("embedding_AminusB" if pair_form == "diff"
                      else "embedding_A_AminusB_AxB")),
            "pair_form": pair_form,
            "classifier": "LogisticRegression","""
assert s.count(old_cfg) == 1, s.count(old_cfg)
s = s.replace(old_cfg, new_cfg)
open(p, "w", encoding="utf-8").write(s)
print("patched feature_method and pair_form")
