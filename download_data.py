import kagglehub

def main():
    print("Downloading Cat vs Dog Dataset...")
    # Download latest version
    path = kagglehub.dataset_download("ashfakyeafi/cat-dog-images-for-classification")
    print("Dataset downloaded successfully!")
    print("Path to dataset files:", path)
    print("\nPlease copy the path above and ensure it is set as DATA_DIR in config.py.")

if __name__ == "__main__":
    main()
