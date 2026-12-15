# Experiment conclusion

## What was done
1. Selected a small quantized base model compatible with local hardware.
2. Prepared a chat-format JSONL dataset across six subjects, with separate validation and test splits.
3. Generated an initial baseline on ten test questions.
4. Trained v1 using SFT/LoRA and evaluated the iteration-40 checkpoint against the same test questions.
5. Diagnosed earlier checkpoints, chat-template prefixes and deterministic versus sampled decoding.
6. Trained v2 at one-tenth the learning rate, keeping the dataset and other settings fixed.
7. Trained v3 with six revised targets, holding other settings fixed.
8. Compared the base, prompt-only, fine-tuned v3 and combined configurations on the same ten validation questions.

## Findings
- V1's validation loss improved, but generation deteriorated into empty-table loops and repetition. Earlier checkpoints also showed the problem.
- Sampling sometimes reduced repetition; matching the training prefix did not reliably resolve it. The diagnostic did not establish an underlying implementation bug.
- Lowering the learning rate eliminated severe table loops on the evaluated v2 validation questions, but did not establish consistently accurate and useful behavior.
- V3 produced almost identical validation loss to v2. Its final comparison did not establish a robust advantage for fine-tuning. Prompt-only responses offered the preferred qualitative balance; the combined approach was often shorter but sometimes omitted mechanisms or introduced factual errors.
- Example: the combined response to the shadow question incorrectly associated higher solar elevation with longer shadows. The prompt-only response explained the direction correctly. See `results/evaluation-v3.txt`.

## Limits
Small base model, 30 training examples, partly synthetic and unreviewed targets, reused development questions, qualitative judgment and a 300-token generation cap. The original test set was inspected and is no longer a fresh final benchmark. No independently validated production-ready model, comprehensive quantitative evaluation or dominant root cause was established. The experiment does not show that fine-tuning is generally inferior to prompting. V2 and v3 were not compared across all configurations in a fresh controlled test. DPO was discussed conceptually, not run.

## Decision
Close this training pilot. Do not continue training the 1.7B model for now. Preserve evidence; prioritize prompt engineering, effective use and integration of accessible existing technology, learning and technical upskilling. The original learning-system objective remains: minimize unnecessary complexity while preserving accuracy, understanding and independent application. The custom software component remains undefined and untested. Define future software needs from observed recurring friction rather than committing to an architecture prematurely.

## Learning outcome
Completed an assisted practical cycle of dataset preparation, local training, inference, checkpoint selection, evaluation and failure diagnosis. This is practical exposure, not independent mastery. Dataset and command preparation and interpretation were AI-assisted; the learner executed the experiments on their machine.
