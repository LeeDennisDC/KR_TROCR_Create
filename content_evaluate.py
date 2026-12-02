"""Run the unchanged ROI evaluator with the three new B3-C model names."""

from src.ocr import evaluate


def main():
    evaluate.AVAILABLE_MODELS = (*evaluate.AVAILABLE_MODELS,
                                "ocr_control_b3c_clean", "ocr_b2_b3c_clean", "ocr_b3c_clean")
    evaluate.main()


if __name__ == "__main__":
    main()
