from config import LABELS, THRESHOLD

def build_report(probs, threshold=THRESHOLD):
    """Template-based structured report from label probabilities.
    Replace/extend with an encoder-decoder or VLM for free-text reports."""
    findings = {l: float(p) for l, p in zip(LABELS, probs) if p >= threshold}
    if findings:
        top = sorted(findings.items(), key=lambda kv: -kv[1])
        lines = [f"- {k.replace('_', ' ')} (confidence {v:.0%})" for k, v in top]
        impression = "Possible abnormalities detected: " + ", ".join(k.replace("_", " ") for k, _ in top) + "."
    else:
        lines = ["- No significant abnormality detected by the model."]
        impression = "No acute abnormality suggested by the model."
    return {
        "findings": findings,
        "text": (
            "EXAM: Chest X-ray\n"
            "FINDINGS:\n" + "\n".join(lines) + "\n"
            f"IMPRESSION: {impression}\n"
            "NOTE: AI-generated draft. Must be reviewed by a qualified radiologist."
        ),
    }

def bleu4(reference, hypothesis):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    return sentence_bleu([reference.split()], hypothesis.split(),
                         weights=(0.25,) * 4, smoothing_function=SmoothingFunction().method1)
