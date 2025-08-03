from datasets import load_dataset

def get_datasets():
    local_dir = "./datasets"
    dataset = load_dataset("roneneldan/TinyStories", cache_dir=local_dir)
    return dataset

if __name__ == "__main__":
    datasets = get_datasets()
    print(datasets)