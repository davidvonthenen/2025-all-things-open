# TorchScript: Quantizing and Exporting Existing AI/ML Models 

This demonstrates how you can extract 2 ML models using PyTorch and TorchScript.

## Purpose

The two example models provided are:

1. A fine-tuned question classifier based on `microsoft/deberta-v3-small`
2. A fine-tuned named entity recognition classifier based on `bert-base-uncased`

Each model was fine-tuned on top of an existing model. That base model (in this case, `microsoft/deberta-v3-small` and `bert-base-uncased`) is your example on how to quantize an existing SLM (small language model); quantize and export your SLM. If you want to specialize the model for tasks like question classification or named entity recognition, add your specialization by fine-tuning, then quantize and export.

## Prerequisites

I have only tested on MacOS, but it should also work on most flavors of Linux.

Using:

- Python 3.11+

I would highly recommend using something like:

- conda - <https://docs.anaconda.com/free/miniconda/>
- venv - <https://docs.python.org/3/library/venv.html>

## Question Classifier

This is a simple(st) example for quantizing a fine-tuned model and exporting using TorchScript.

### Setup

Install the required packages by running in your (virtual) environment:

```bash
pip install -r requirements.txt
```

### (Optional) Training the Question Model

Download the Dataset:

- Primary Download: [https://drive.google.com/file/d/1MGBlcFE7XcHSOK54HJXWxUKudKtCT6Po/view?usp=drive_link](https://drive.google.com/file/d/1MGBlcFE7XcHSOK54HJXWxUKudKtCT6Po/view?usp=drive_link)
- Alternate Download: [https://drive.google.com/file/d/1Wy2zo2FGnxdfprtIT2AIClDiAPKzEq6g/view?usp=drive_link](https://drive.google.com/file/d/1Wy2zo2FGnxdfprtIT2AIClDiAPKzEq6g/view?usp=drive_link)

To build the ML classifier for your typical GPU workload and create a safetensor checkpoint that is portable (saved to the `question_model` folder), execute the following:

```bash
cd ./1_question/train
python main.py
```

> **IMPORTANT**: The train step should be run on a typical GPU-based system. Otherwise, this could take hours!

**OR** you can take the shortcut and download a pre-built model using the links below:

- Primary Download: [https://drive.google.com/file/d/1nH4FWHhyh9uNlSpGSnbkhhBVsKmK87b-/view?usp=drive_link](https://drive.google.com/file/d/1nH4FWHhyh9uNlSpGSnbkhhBVsKmK87b-/view?usp=drive_link)
- Alternate Download: [https://drive.google.com/file/d/1mgs5hMquxzxwwZ8hhxTWl_KrC9ii-tjZ/view?usp=drive_link](https://drive.google.com/file/d/1mgs5hMquxzxwwZ8hhxTWl_KrC9ii-tjZ/view?usp=drive_link)

### Quantize and Export for Inference

Now we want to quantize this down and export using the TorchScript runtime:

```bash
cd ./1_question/train
python quant_and_convert_action_script.py
```

Copy this exported model `export_out` into the inference folder. This inference folder, `./1_question/inference`, represents where you would run this on Ubuntu on an Edge device. Then run an example by executing the following command:

```bash
cp -r ./1_question/train/export_out ./1_question/inference
cd ./1_question/inference
python inference.py
```

## Example: Named Entity Recognition Classifier

This is a slightly more complex example for quantizing a fine-tuned model and exporting using TorchScript.

### Setup

Install the required packages by running in your (virtual) environment:

```bash
pip install -r requirements.txt
```

### (Optional) Training the NER Model

Download the Dataset:

- Primary Download: [https://drive.google.com/file/d/1eHxpWWcg7SK1q2f8zzE6xY9WajgZtzcZ/view?usp=drive_link](https://drive.google.com/file/d/1eHxpWWcg7SK1q2f8zzE6xY9WajgZtzcZ/view?usp=drive_link)
- Alternate Download: [https://drive.google.com/file/d/1nwdlD9couMGSAoIPaKZmGId7gEtcapaM/view?usp=drive_link](https://drive.google.com/file/d/1nwdlD9couMGSAoIPaKZmGId7gEtcapaM/view?usp=drive_link)

To build the ML classifier for your typical GPU workload and create a safetensor checkpoint that is portable (saved to the `ner_model` folder), execute the following:

```bash
cd ./2_named_entity_recognition/train
python main.py
```

> **IMPORTANT**: The train step should be run on a typical GPU-based system. Otherwise, this could take hours!

**OR** you can take the shortcut and download a pre-built model using the links below:

- Primary Download: [https://drive.google.com/file/d/14ODBIq8P5uL1h8H5IyNfsvdQh3rVChIC/view?usp=drive_link](https://drive.google.com/file/d/14ODBIq8P5uL1h8H5IyNfsvdQh3rVChIC/view?usp=drive_link)
- Alternate Download: [https://drive.google.com/file/d/1zDLNmdICnUxXeGvUbCtGICFTIpdd4mBA/view?usp=drive_link](https://drive.google.com/file/d/1zDLNmdICnUxXeGvUbCtGICFTIpdd4mBA/view?usp=drive_link)

### Quantize and Export for Inference

Now we want to quantize this down and export using the TorchScript runtime:

```bash
cd ./2_named_entity_recognition/train
python quant_and_convert_action_script.py
```

Copy this exported model `export_out_ner` into the inference folder. This inference folder, `./2_named_entity_recognition/inference`, represents where you would run this on Ubuntu on an Edge device. Then run an example by executing the following command:

```bash
cp -r ./2_named_entity_recognition/train/export_out_ner ./2_named_entity_recognition/inference
cd ./2_named_entity_recognition/inference
python inference.py
```

## Voice Assistant Demo on Raspberry Pi 4 8GB

Run the final demo on a Raspberry Pi 4 8GB.

### Setup

Install the required packages by running in your (virtual) environment:

```bash
pip install -r requirements.txt
```

Copy the `int8` Question and NER models exported using TorchScript.

### Running the Demo

Create three console windows and execute the following in each window, respectively.

```bash
cd ./1_question/inference
python service.py
```

```bash
cd ./2_named_entity_recognition/inference
python service.py
```

```bash
cd ./3_iot_demo
python demo.py
```

Have fun!
