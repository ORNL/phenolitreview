#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import argparse
import requests
import pandas as pd
import seaborn as sns
from datasets import Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

import json
import warnings

parser = argparse.ArgumentParser(
    description="Train a BioBERT model for literature review classification.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--label_data",
    type=str,
    default="train_data.csv",
    help="Path to the sample labeled data CSV file.",
)
parser.add_argument(
    "--pretrained_model",
    type=str,
    default="dmis-lab/biobert-v1.1",
    help="Path to the tokenizer.",
)
parser.add_argument(
    "--training_data_path",
    type=str,
    default=os.getcwd() + "/training_data/full_text/",
    help="Path to the training data.",
)
parser.add_argument(
    "--num_epochs", type=int, default=10, help="Number of training epochs."
)
parser.add_argument(
    "--num_samples",
    type=int,
    default=-1,
    help="Number of samples to use for training and evaluation. Set to -1 to use all data.",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default=os.getcwd() + "/fulltext_model/",
    help="Path to the output directory.",
)
args = parser.parse_args()

warnings.filterwarnings("ignore")

# Variables to set the number of epochs and samples
num_epochs = args.num_epochs
num_samples = args.num_samples  # set this to -1 to use all data

label_data = args.label_data
biobert_tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model)
training_data_path = "training_data/full_text/"


# In[ ]:


# This is for ignoring SSL
# import requests
# from huggingface_hub import configure_http_backend

# def backend_factory() -> requests.Session:
#    session = requests.Session()
#    session.verify = False
#    return session

# configure_http_backend(backend_factory=backend_factory)


# In[ ]:


def prepare_label(label):
    if str(label).lower() == "no":
        return False
    if str(label).lower() == "yes":
        return True


# In[ ]:


def getPaperbyPubMedID(pubmedid, fulltext=False):
    url = (
        "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/%s/unicode"
        % pubmedid
    )
    # print(url)
    response = requests.get(url, verify=False, timeout=6000)

    try:
        json_obj = json.loads(response.content)
        if fulltext:
            title = json_obj[0]["documents"][0]["passages"][0]["text"]
            full_text = ""
            for ps in json_obj[0]["documents"][0]["passages"]:
                if ps["infons"]["section_type"] != "TABLE":
                    full_text += ps["text"] + "\n"

            print("PMC_FullText-", pubmedid, title, end="\r")
            return full_text
        else:
            title = json_obj[0]["documents"][0]["passages"][0]["text"]
            abstract = ""
            for ps in json_obj[0]["documents"][0]["passages"]:
                if ps["infons"]["section_type"] == "ABSTRACT":
                    abstract += ps["text"] + "\n"

            print("PMC-", pubmedid, title, end="\r")
            return title + "\n" + abstract

    except ValueError:
        # print("Not available in PMC, Reponse code: ", response.content)
        url = (
            "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pubmed.cgi/BioC_json/%s/unicode"
            % pubmedid
        )
        # print(url)
        response = requests.get(url, verify=False, timeout=6000)
        if response.status_code != 200:
            print("Not available in PubMed, Reponse code: ", response.status_code)
            return ""

        # For pubmed API
        json_obj = json.loads(response.content)
        title = json_obj[0]["documents"][0]["passages"][0]["text"]
        abstract = ""
        for ps in json_obj[0]["documents"][0]["passages"]:
            if ps["infons"]["type"] == "abstract":
                abstract += ps["text"] + "\n"

        print("PubMed-", pubmedid, title, end="\r")
        return title + " " + abstract


# In[ ]:


def download_papers(path, pubmedid):
    file_path = path + str(pubmedid) + ".txt"
    if os.path.exists(file_path) == False:
        os.makedirs(path, exist_ok=True)
        text = getPaperbyPubMedID(pubmedid, fulltext=True)
        with open(path + str(pubmedid) + ".txt", "w", encoding="utf-8") as file:
            file.write(text)


# In[ ]:


def read_text_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        return None  # Return None if the file is not found


# In[ ]:


df = pd.read_csv(label_data)
df = df.drop_duplicates(subset=["PMID"])
df = df[df["Label"].str.lower().isin(["no", "yes"])]  # Use only yes or no
df["label"] = df["Label"].apply(prepare_label)
df["PMID"].map(lambda x: download_papers(training_data_path, x))
df["text"] = df["PMID"].map(
    lambda x: read_text_file(training_data_path + str(x) + ".txt")
)
df["Size"] = df["text"].apply(len)
df["Words"] = df["text"].map(lambda x: len(x.split()))

print(df.head())


# In[ ]:


def tokenize_function(examples):
    return biobert_tokenizer(examples["text"], padding="max_length", truncation=True)


# In[ ]:


def slice_dataset(df_dataset, text_column, tokenizer, max_length=512, stride=0):
    """Slices a dataset into multiple rows if the tokenized text exceeds max_length."""

    new_rows = []

    for _, row in df_dataset.iterrows():
        text = row[text_column]
        tokens = tokenizer.encode(text, add_special_tokens=True)

        if len(tokens) <= max_length:
            new_rows.append(row)
        else:
            start = 0
            while start < len(tokens):
                end = min(start + max_length, len(tokens))
                new_row = row.copy()
                new_text = tokenizer.decode(tokens[start:end], skip_special_tokens=True)
                new_row[text_column] = new_text
                new_row["Size"] = len(new_text)
                new_row["Words"] = len(new_text.split())

                new_rows.append(new_row)
                start = end - stride  # Overlap for context

    return pd.DataFrame(new_rows)


# In[ ]:


new_df = slice_dataset(df, "text", biobert_tokenizer)
print(new_df.head(10))


# In[ ]:


ax = sns.countplot(x="label", data=new_df)
ax.bar_label(ax.containers[0])
plt.title("Class distribution")
plt.savefig("class_distribution.png")


# In[ ]:


dataset = Dataset.from_pandas(new_df)
tokenized_datasets = dataset.map(tokenize_function, batched=True)


# In[ ]:


tokenized_datasets = tokenized_datasets.train_test_split(test_size=0.3)


# In[ ]:


if num_samples == -1:
    small_train_dataset = tokenized_datasets["train"].shuffle(seed=42)
    small_eval_dataset = tokenized_datasets["test"].shuffle(seed=42)
else:
    small_train_dataset = (
        tokenized_datasets["train"].shuffle(seed=42).select(range(num_samples))
    )
    small_eval_dataset = (
        tokenized_datasets["test"].shuffle(seed=42).select(range(num_samples))
    )


# In[ ]:


# Data Exploration
train_df = pd.DataFrame(small_train_dataset)
ax = sns.countplot(x="label", data=train_df)
ax.bar_label(ax.containers[0])
plt.title("Class distribution")
plt.savefig("train_class_distribution.png")


# In[ ]:


eval_df = pd.DataFrame(small_eval_dataset)
ax = sns.countplot(x="label", data=eval_df)
ax.bar_label(ax.containers[0])
plt.title("Class distribution")
plt.savefig("eval_class_distribution.png")


# In[ ]:


eval_df.head()


# In[ ]:


# Step 3: Load pre-trained model
model = AutoModelForSequenceClassification.from_pretrained(
    args.pretrained_model, num_labels=2
)
# model = AutoModelForSequenceClassification.from_pretrained('junghoon_model')


# In[ ]:


# get_ipython().run_cell_magic('time', '', '# Step 4: Define training arguments\ntraining_args = TrainingArguments("test_trainer", eval_strategy="epoch", no_cuda=True, num_train_epochs=num_epochs, logging_steps=100)\n\n# Step 5: Create Trainer instance and train\ntrainer = Trainer(\n    model=model, args=training_args, train_dataset=small_train_dataset, eval_dataset=small_eval_dataset\n)\n\ntrainer.train()\n')

# Step 4: Define training arguments
training_args = TrainingArguments(
    output_dir=args.output_dir,
    eval_strategy="epoch",
    use_cpu=True,
    num_train_epochs=num_epochs,
    logging_steps=100,
)

# Step 5: Create Trainer instance and train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=small_train_dataset,
    eval_dataset=small_eval_dataset,
)

trainer.train()

# In[ ]:


# Step 6: Evaluation
predictions = trainer.predict(small_eval_dataset)

# Confusion matrix
cm = confusion_matrix(small_eval_dataset["label"], predictions.predictions.argmax(-1))
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")

# ROC Curve
fpr, tpr, _ = roc_curve(small_eval_dataset["label"], predictions.predictions[:, 1])
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(1.618 * 5, 5))
plt.plot(fpr, tpr, color="darkorange", lw=2, label="ROC curve (area = %0.2f)" % roc_auc)
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver operating characteristic")
plt.legend(loc="lower right")
plt.savefig("roc_curve.png")


def main():
    return 0


if __name__ == "__main__":
    exit(main())


# In[ ]:
