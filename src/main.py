import subprocess
import sys
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))


def run_file(filename):
    file_path = os.path.join(SRC_DIR, filename)

    result = subprocess.run(
        [sys.executable, file_path],
        cwd=SRC_DIR
    )

    if result.returncode != 0:
        print(f"\nError while running {filename}")
        return False

    return True


def run_complete_project():

    files = [
        "data_loading.py",
        "data_cleaning.py",
        "data_analysis.py",
        "visualization.py",
        "preprocessing.py",
        "train_multiple_models.py",
        "model_comparison.py",
        "select_best_model.py"
    ]

    for file in files:

        print("\n" + "=" * 60)
        print(f"Running: {file}")
        print("=" * 60)

        if not run_file(file):
            return

    print("\n" + "=" * 60)
    print("PROJECT TRAINING COMPLETED")
    print("=" * 60)


def run_prediction():

    print("\n" + "=" * 60)
    print("DIABETES PREDICTION")
    print("=" * 60)

    run_file("predict.py")


while True:

    print("\n")
    print("=" * 60)
    print("       DIABETES PREDICTION PROJECT")
    print("=" * 60)

    print("1. Run Complete Project")
    print("2. Predict Diabetes")
    print("3. Exit")

    choice = input("\nEnter your choice: ")

    if choice == "1":

        run_complete_project()

    elif choice == "2":

        run_prediction()

    elif choice == "3":

        print("\nProgram exited.")
        break

    else:

        print("\nInvalid choice. Please select 1, 2, or 3.")