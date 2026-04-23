import pandas as pd

for classifier in ['vssm_tiny', 'rn50_c1000']:
    for sigma in ['vssm_tiny','rn50_c1000']:
        for eps in [2,4,8]:
            # Load the CSV file
            df = pd.read_csv(f"results/image_net/BioIr/class_pgd/{classifier}/bioir_eval_results@eps={eps},adv_trained_on={sigma}.csv")

            # Assuming the columns are: [index, ground_truth, model_pred, adv_pred, purified_pred]
            ground_truth = df.iloc[:, 1]
            model_pred = df.iloc[:, 2]
            adv_pred = df.iloc[:, 3]
            purified_pred = df.iloc[:, 4]

            # Calculate accuracies
            clean_acc = (model_pred == ground_truth).mean()
            adv_acc = (adv_pred == ground_truth).mean()
            purified_acc = (purified_pred == ground_truth).mean()

            print(f"CLASSIFIER: {classifier}, SIGMA: {sigma}, EPS: {eps}")
            print(f"Clean Accuracy: {clean_acc:.4f}")
            print(f"Adversarial Accuracy: {adv_acc:.4f}")
            print(f"Purified Accuracy: {purified_acc:.4f}")