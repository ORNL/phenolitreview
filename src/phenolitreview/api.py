#!/usr/bin/env python3
import json
import datetime
import os
import logging
import requests
import argparse
import pandas as pd
from tornado.web import Application, RequestHandler
from tornado.ioloop import IOLoop
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)
parser = argparse.ArgumentParser(
    description="Literature Review API",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "-p", "--port", type=int, default=3004, help="Port to run the API on"
)
parser.add_argument(
    "--prediction_strategy",
    type=str,
    default="weighted_average",
    help="Strategy to aggregate predictions (weighted_average or max)",
)
parser.add_argument(
    "--model_path",
    type=str,
    default=os.getcwd() + "/fulltext_model",
    help="Path to the pre-trained model",
)
parser.add_argument(
    "--input_text_dir",
    type=str,
    default=os.getcwd() + "/input_texts.dir/",
    help="Directory to save input texts",
)
# Clarify what this variable is for and how it should be used, or remove it if it's not needed
parser.add_argument(
    "--input_list_file",
    type=str,
    default=os.getcwd() + "/input_list.txt",
    help="File to save input list",
)
parser.add_argument(
    "--biobert_tokenizer",
    type=str,
    default="dmis-lab/biobert-v1.1",
    help="Biobert tokenizer model name",
)
args = parser.parse_args()
# from bioc import biocjson

port = args.port
input_text_path = args.input_text_dir
input_list_file = args.input_list_file

# biobert_tokenizer = None
# model = None
biobert_tokenizer = AutoTokenizer.from_pretrained(args.biobert_tokenizer)
model = AutoModelForSequenceClassification.from_pretrained(args.model_path)

prediction_strategy = args.prediction_strategy  # or max


# pylint: disable=W0223
class NewHandler(RequestHandler):
    def set_default_headers(self):
        self.set_header("Content-Type", "application/json")
        self.set_header("Access-Control-Allow-Origin", "*")
        self.set_header("Access-Control-Allow-Methods", "POST,GET,PUT,OPTIONS")
        self.set_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Depth, User-Agent, X-File-Size,X-Requested-With, X-Requested-By,If-Modified-Since,X-File-Name,Cache-Control",
        )


def slice_text(text, tokenizer, max_length=512, stride=0):

    text_list = []
    tokens = tokenizer.encode(text, add_special_tokens=True)

    if len(tokens) <= max_length:
        text_list.append(text)
    else:
        start = 0
        while start < len(tokens):
            end = min(start + max_length, len(tokens))
            sub_text = tokenizer.decode(tokens[start:end], skip_special_tokens=True)
            text_list.append(sub_text)
            start = end - stride  # Overlap for context

    return text_list


def predictRawText(input_text, isSlicing=True):
    outputs = []
    if not isSlicing:
        sample_inputs = biobert_tokenizer(
            input_text,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        predictions = model(**sample_inputs)
        output_obj = predictions.logits.softmax(dim=-1).tolist()[0]
        outputs.append({"score": output_obj[1], "size": len(input_text)})
    else:
        text_list = slice_text(input_text, biobert_tokenizer)
        for text in text_list:
            sample_inputs = biobert_tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            predictions = model(**sample_inputs)
            output_obj = predictions.logits.softmax(dim=-1).tolist()[0]
            outputs.append({"score": output_obj[1], "size": len(text)})
    return outputs


def predictPubMed(pubmedids, isSave, isFullText):
    result = []
    status = ""
    items = pubmedids.split(",")
    for pubmedid in items:
        article = getPaperbyPubMedID(pubmedid, isFullText)
        if article["type"] != "NA":
            contents = ""
            if article["type"] == "fulltext":
                contents = article["fulltext"]
            else:
                contents = article["title"] + "\n\n" + article["abstract"]
            if isSave:
                with open(
                    input_text_path + pubmedid + ".txt", "w", encoding="utf-8"
                ) as f:
                    f.write(contents)
                f.close()
            output = predictRawText(contents)
            df = pd.DataFrame(output)
            score = -1
            if prediction_strategy == "weighted_average":
                score = (df["size"] * df["score"]).sum() / df["size"].sum()
            elif prediction_strategy == "max":
                score = df["score"].max()
            article["output"] = float(score)
            result.append(article)
            status = "success"
        else:
            status = "Fail in Get the PubMed Article: " + pubmedid
            logger.info(status)

    return {"status": status, "result": result}


def getPaperbyPubMedID(pubmedid, fulltext=True):
    url = (
        "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/%s/unicode"
        % pubmedid
    )
    # logger.info(url)
    response = requests.get(url, verify=True, timeout=6000)

    try:
        json_obj = json.loads(response.content)
        if fulltext:
            title = json_obj[0]["documents"][0]["passages"][0]["text"]
            abstract = ""
            full_text = ""
            for ps in json_obj[0]["documents"][0]["passages"]:
                if ps["infons"]["section_type"] == "ABSTRACT":
                    abstract += ps["text"] + "\n"
                if ps["infons"]["section_type"] != "TABLE":
                    full_text += ps["text"] + "\n"

            logger.info("Sucess: PMC_FullText-%s, %s", pubmedid, title)
            return {
                "pubmedid": pubmedid,
                "title": title,
                "abstract": abstract,
                "fulltext": full_text,
                "type": "fulltext",
            }
        else:
            title = json_obj[0]["documents"][0]["passages"][0]["text"]
            abstract = ""
            for ps in json_obj[0]["documents"][0]["passages"]:
                if ps["infons"]["section_type"] == "ABSTRACT":
                    abstract += ps["text"] + "\n"

            logger.info("Success: PubMed-%s, %s", pubmedid, title)
            return {
                "pubmedid": pubmedid,
                "title": title,
                "abstract": abstract,
                "type": "abstract",
            }
    except ValueError:
        # logger.info("Not available in PMC, Reponse code: ", response.content)
        url = (
            "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pubmed.cgi/BioC_json/%s/unicode"
            % pubmedid
        )
        # logger.info(url)
        response = requests.get(url, verify=True, timeout=6000)
        if response.status_code != 200:
            logger.info(
                "Not available in PubMed, Reponse code: %s", response.status_code
            )
            return {"pubmedid": pubmedid, "title": "", "abstract": "", "type": "NA"}

        # For pubmed API
        try:
            json_obj = json.loads(response.content)
        except ValueError:
            return {
                "pubmedid": pubmedid,
                "title": "",
                "abstract": "",
                "type": "NA",
            }
        title = json_obj[0]["documents"][0]["passages"][0]["text"]
        abstract = ""
        for ps in json_obj[0]["documents"][0]["passages"]:
            if ps["infons"]["type"] == "abstract":
                abstract += ps["text"] + "\n"

        logger.info("Success: PubMed-%s, %s", pubmedid, title)
        return {
            "pubmedid": pubmedid,
            "title": title,
            "abstract": abstract,
            "type": "abstract",
        }


def make_app():
    urls = [
        ("/predict/", predictProcess),
        ("/liveness/", health_process),
        ("/health/", pubmed_health_process),
        # ("/getreport/", GetReport),
    ]
    return Application(urls, debug=True, compress_response=True)


class pubmed_health_process(NewHandler):
    def get(self):
        self.set_header("Content-Type", "application/json")
        # pubmed.cgi gives abstracts
        abstract_check_url = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pubmed.cgi/BioC_json/17299597/unicode"
        # pmcoa.cgi gives full text results
        fulltext_check_url = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/bioc_json/PMC1790863/unicode"

        # Check abstract
        pubmed_response = requests.get(abstract_check_url, verify=True, timeout=6000)
        abstract_healthy = False
        try:
            pubmed_json = json.loads(pubmed_response.text)
            if int(pubmed_json[0]["documents"][0]["id"]) == 17299597:
                abstract_healthy = True
        except ValueError:
            pass

        # Check fulltext
        pmcoa_response = requests.get(fulltext_check_url, verify=True, timeout=6000)
        fulltext_healthy = False
        try:
            pubmed_json = json.loads(pmcoa_response.text)
            if pubmed_json[0]["documents"][0]["id"] == "PMC1790863":
                fulltext_healthy = True
        except ValueError:
            pass

        result = {
            "result_status": "success",
            "pubmed_http_code": pubmed_response.status_code,
            "pmcoa_http_code": pmcoa_response.status_code,
            "pubmed_healthy": abstract_healthy,
            "pmcoa_healthy": fulltext_healthy,
        }
        self.write(json.dumps(result))


class health_process(NewHandler):
    def get(self):
        self.set_header("Content-Type", "application/json")
        result = {"result_status": "success"}
        self.write(json.dumps(result))


class predictProcess(NewHandler):
    def post(self):
        self.set_header("Content-Type", "application/json")
        try:
            input_data = json.loads(self.request.body)
        except ValueError:
            logger.warning("Failed to parse request")
            self.write({"result_status": "fail", "result": "Malformed input"})
            return

        logger.info(input_data)
        if input_data["type"] == "text":
            output = predictRawText(input_data["data"])
            df = pd.DataFrame(output)
            score = -1
            if prediction_strategy == "weighted_average":
                score = (df["size"] * df["score"]).sum() / df["size"].sum()
            elif prediction_strategy == "max":
                score = df["score"].max()

            self.write(json.dumps({"result_status": "success", "result": float(score)}))
        elif input_data["type"] == "pubmed":
            rev = predictPubMed(input_data["data"], isSave=True, isFullText=True)
            if rev["status"] == "success":
                self.write(
                    json.dumps(
                        {
                            "result_status": "success",
                            "result": json.dumps(rev["result"]),
                        }
                    )
                )
                # Leave out the full text; too noisy
                logger_output = {
                    key: value
                    for key, value in rev["result"][0].items()
                    if key != "fulltext" and key != "abstract"
                }
                logger.info(logger_output)
                logger.info("Prediction process is successfully done")
            else:
                self.write(
                    json.dumps({"result_status": "fail", "result": rev["status"]})
                )
                logger.warning("Prediction process failed: %s", rev["status"])

        else:
            self.write(json.dumps({"result_status": "fail", "result": "Unknown Type"}))
            logger.warning("Prediction process failed: Unknown error")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(funcName)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    app = make_app()
    app.listen(port)

    logger.info("Ready")

    IOLoop.instance().start()
    return 0


if __name__ == "__main__":
    exit(main())

# POST test
# curl -d '{"type": "pubmed", "data":"36471333"}' -H "Accept: application/json" -X POST http://localhost:3004/predict/
