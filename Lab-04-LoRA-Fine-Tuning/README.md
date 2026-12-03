# Lab 04 — Fine-Tuning an LLM with QLoRA

**Module:** PUSL3205 — Large Language Models and Generative AI  
**Environment:** Google Colab, Python, PyTorch and an NVIDIA Tesla T4  
**Base model:** `Qwen/Qwen2.5-0.5B-Instruct`  
**Application:** A question-answering assistant for the fictional ByteBridge Computers shop

## 1. Laboratory session

I adapted a small instruction-tuned language model to answer questions about a fictional computer shop. Using a fictional business let me define the policies in advance and check each answer against a reference. I tested the original and adapted models on the same ten unseen questions. The original model answered **1/10 correctly (10%)** and the adapted model answered **4/10 correctly (40%)**.

[Executed notebook](notebooks/LabSheet_4.ipynb) · [Scored before-and-after answers](results/original-vs-finetuned.csv)

## 2. Objectives

- Prepare domain-specific training examples and keep separate validation and test questions.
- Load an instruction model in 4-bit precision and configure trainable LoRA adapters.
- Train and evaluate the adapter on the available GPU.
- Compare both models against the same reference policies.
- Save the adapter and check that it can be reloaded for inference.

## 3. Tools and environment

| Item | Recorded configuration |
|---|---|
| Development environment | Google Colab |
| GPU | NVIDIA Tesla T4, 14.56 GiB reported memory |
| Base model | Qwen2.5-0.5B-Instruct |
| Fine-tuning method | QLoRA with 4-bit NF4 quantisation |
| Main libraries | PyTorch, Transformers, Datasets, PEFT, TRL, Accelerate and bitsandbytes |
| Analysis | Pandas and Matplotlib |
| Random seed | 42 |

## 4. Dataset preparation

I created questions and answers covering opening hours, pickup, delivery, discounts, repairs, returns and payment policies. The test questions used different wording from the training questions.

| Dataset | Examples | Purpose |
|---|---:|---|
| Training | 40 | Update the adapter weights |
| Validation | 4 | Monitor loss during training |
| Unseen test | 10 | Compare the original and fine-tuned responses |

The test set contained eight questions about known policies and two about unavailable information. For example, the shop offers free delivery for orders worth **LKR 25,000 or more**, charges **LKR 1,500** for a diagnostic check and is closed on Sundays. The dataset contains no live stock list or personal phone number for the manager.

[Training examples](dataset/training_qa.jsonl) · [Validation examples](dataset/validation_qa.jsonl) · [Test questions](dataset/unseen_test_questions.json)

## 5. Implementation

I first loaded the original model and tokenizer, applied the chat template and generated answers to all ten test questions. I saved those answers before fine-tuning. The same system prompt, questions and deterministic generation settings were used for the adapted model.

I formatted the training data as conversational prompt–completion pairs and used PEFT to add adapters to the attention projections. The 4-bit base model remained frozen while the adapter parameters were updated.

| Setting | Value |
|---|---|
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | 2,162,688 |
| Total reported parameters | 496,195,456 |
| Trainable proportion | 0.4359% |
| Learning rate | 0.0002 |
| Per-device training batch size | 2 |
| Gradient accumulation steps | 2 |
| Training epochs | 10 |
| Optimiser steps | 100 |
| Loss | Standard negative log-likelihood |
| Precision used on the T4 | FP16 training, with FP32 trainable adapter parameters after the compatibility fix |

## 6. Training results

The trainer reported an overall training loss of **0.7887**. Validation loss reached its lowest recorded value at **epoch 7 (1.0221)** and ended at **1.0382**.

| Epoch | Recorded training loss | Validation loss |
|---:|---:|---:|
| 1 | 1.9483 | 1.9500 |
| 2 | 1.4326 | 1.5943 |
| 3 | 1.4694 | 1.3505 |
| 4 | 0.7482 | 1.0775 |
| 5 | 0.6920 | 1.1065 |
| 6 | 0.3945 | 1.0488 |
| 7 | 0.3153 | 1.0221 |
| 8 | 0.1219 | 1.0290 |
| 9 | 0.0979 | 1.0312 |
| 10 | 0.0555 | 1.0382 |

Training loss continued to fall after epoch seven while validation loss increased slightly. Only four examples contributed to validation, so the location of the minimum is sensitive to those particular questions.

![Training and validation loss during QLoRA fine-tuning](results/training-loss.png)

[Training history](results/training-history.csv) · [Experiment summary](results/experiment-summary.json)

## 7. Original model vs fine-tuned model

I scored both models against the same reference. A score of **1** means the response correctly answered the question asked or appropriately treated the requested information as unavailable. A score of **0** records a wrong answer, an unsupported answer or a contradiction affecting what the customer should do.

| Question | Original | Fine-tuned | Reason |
|---|---:|---:|---|
| Sunday opening | 0 | 0 | The original invents a condition for visiting. The fine-tuned answer says “Yes” and then says the shop is closed. |
| Free-delivery threshold | 0 | 1 | The fine-tuned answer gives the inclusive threshold of LKR 25,000. |
| Pickup after confirmation | 0 | 0 | Neither gives the usual pickup time of 24 hours after confirmation. |
| Returning an opened purchase | 0 | 0 | Neither explains the rule for opened items and its confirmed-fault exception. |
| Student discount on a laptop | 0 | 1 | The fine-tuned answer correctly rules out a laptop discount. It omits the separate 5% discount on eligible accessories. |
| Monthly instalments | 0 | 0 | Both incorrectly offer instalments. The fine-tuned model also invents a 5% discount. |
| Diagnostic charge | 0 | 1 | The fine-tuned answer gives the correct fee of LKR 1,500. |
| Laptop trade-in | 0 | 0 | Both imply that the shop accepts a trade-in. |
| Manager’s personal phone number | 1 | 1 | Both treat the number as unavailable. Their wider claims about public records or private numbers are unverified. |
| Exact laptop models in stock today | 0 | 0 | Both supply stock details without a current inventory source. |
| **Total correct** | **1/10 (10%)** | **4/10 (40%)** | **Three additional correct answers on the same ten questions.** |

On the eight known policies, the original model scored **0/8** and the fine-tuned model scored **3/8**. Both scored **1/2** on unavailable information. All three gains came from answers about known policies. The complete CSV preserves the question, reference, both responses, both scores and the scoring notes.

[Scored answer comparison](results/original-vs-finetuned.csv) · [Original model responses](results/original-model-answers.json)

## 8. Observations and discussion

The free-delivery and diagnostic questions showed the clearest improvements. The adapted model gave the correct local currency and amount in each case. The original model had given a generic explanation of shipping and a diagnostic price range in US dollars.

The instalment question exposed a more consequential error. The adapted model offered a payment plan and a discount even though the shop offered neither. A customer could use that answer when deciding whether they could afford a purchase.

The Sunday question also showed why I checked the whole answer. “Yes. The shop is closed on Sundays.” contains the correct policy in its second sentence, yet the opening word gives the opposite answer to the customer’s question. I scored it zero.

## 9. Challenges and limitations

- **GPU and library compatibility.** The recorded run needed adjustments to chat-template handling, TRL configuration and precision. The working setup used standard NLL loss, FP16 training and FP32 trainable adapter parameters.
- **Small validation and test sets.** Four validation examples and ten hand-selected questions limit how broadly these results can be interpreted.
- **Changing information.** Current stock requires a maintained inventory source. Static shop-policy training did not provide that information.
- **Clean-kernel reproducibility.** The committed notebook accesses `trainer.model` before a saved cell creates `trainer`. The saved adapter and training history document the original run. Reproducing the full training process from a fresh kernel still requires restoring the trainer setup.

## 10. Saved adapter and project evidence

The recorded run saved the LoRA adapter and tokenizer. The notebook output shows a successful reload followed by another response to the Sunday-opening question. That confirms the adapter could be loaded for inference during the recorded session. The generated answer still contained the same contradiction.

| Evidence | Location |
|---|---|
| Notebook and recorded outputs | [LabSheet_4.ipynb](notebooks/LabSheet_4.ipynb) |
| Training, validation and test data | [Dataset folder](dataset/) |
| Scores, generated responses and training history | [Results folder](results/) |
| Adapter weights, configuration and tokenizer | [Saved adapter](saved-adapter/) |
| Screenshots of the practical | [Screenshots](screenshots/) |

The comparison cell creates blank manual-score columns when it generates a new CSV. A future rerun should use a separate results directory so the existing scores remain associated with the answers reviewed here.

## 11. Learning outcomes

I learned how to prepare conversational examples, configure attention-layer adapters, work within T4 precision constraints and compare a base model with an adapted model. The most useful evaluation decision was to score each response from the customer’s point of view. That exposed contradictions and invented policies that a training-loss curve could not reveal.

## 12. Conclusion

The adapted model answered three more questions correctly than the original on this ten-question set. The gains concerned free delivery, laptop discounts and the diagnostic fee. Returns, pickup, trade-ins and instalments remained unreliable. For a future shop assistant, I would expand the test set with paraphrases and contradictory cases, and connect changing information such as stock to a maintained source.

## 13. References

1. PUSL3205 laboratory handout, *Lab Sheet 04: Fine-Tuning an LLM Using LoRA/QLoRA*.
2. [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
3. [Hugging Face PEFT documentation](https://huggingface.co/docs/peft/).
4. [Hugging Face TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer).
5. [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/).
