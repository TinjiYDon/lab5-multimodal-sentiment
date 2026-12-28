# Experiment analysis summary (auto-generated)

## 3-seed averaged validation probabilities (ensemble diagnostic)
| model | loss | acc | macro F1 | neutral F1 |
|---|---|---|---|---|
| text_only | ce | 0.7029 | 0.5987 | 0.3846 |
| image_only | ce | 0.7241 | 0.5950 | 0.3333 |
| late_avg | ce | 0.7353 | 0.6276 | 0.3902 |
| concat | ce | 0.7428 | 0.6465 | 0.4387 |
| gated | ce | 0.7328 | 0.6302 | 0.4183 |
| text_only | wce | 0.6879 | 0.5938 | 0.3766 |
| image_only | wce | 0.6891 | 0.6148 | 0.4251 |
| late_avg | wce | 0.7129 | 0.6359 | 0.4402 |
| concat | wce | 0.7328 | 0.6513 | 0.4541 |
| gated | wce | 0.7366 | 0.6530 | 0.4641 |

## Gate stats (gated + WCE, averaged over seeds per sample)
{
  "mean_g_text": 0.9064779877662659,
  "std_g_text": 0.022322678938508034,
  "min_g_text": 0.6786746978759766,
  "max_g_text": 0.9502048492431641,
  "q25_g_text": 0.8954325318336487,
  "median_g_text": 0.9101068377494812,
  "q75_g_text": 0.9200968742370605,
  "mean_g_text_by_true_class": {
    "positive": 0.9052156805992126,
    "neutral": 0.9196937084197998,
    "negative": 0.9043576717376709
  },
  "mean_g_text_by_pred_class": {
    "positive": 0.9047837853431702,
    "neutral": 0.9186936020851135,
    "negative": 0.9048159122467041
  },
  "mean_g_text_text_only_correct": 0.9065786600112915,
  "mean_g_text_text_only_wrong": 0.9062559604644775,
  "mean_g_text_fusion_correct": 0.9062045812606812,
  "mean_g_text_fusion_wrong": 0.9072424173355103,
  "corr_g_text_with_text_correct": 0.006696970685193856
}

## Complementarity (validation, WCE, 3-seed ensemble probabilities)
{
  "text_only_acc": 0.6878901373283396,
  "image_only_acc": 0.6891385767790262,
  "both_correct": 416,
  "only_text_correct": 135,
  "only_image_correct": 136,
  "both_wrong": 114,
  "gated_correct_on_both_wrong": 16,
  "gated_correct_on_only_text": 55,
  "gated_correct_on_only_image": 114,
  "gated_total_correct": 590,
  "concat_total_correct": 587,
  "n_val": 801
}

## Bad cases (gated+WCE ensemble val errors)
count=211; see outputs/bad_cases.csv