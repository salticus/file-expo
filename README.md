# File Expo

Display the contents of a binary file in color, with explanations of the file type.

---
Refined: display a summary of an LLM file. Explain the purpose of various sections. Allow comparison to other LLM file formats.
Quickstart:

    uv run ./fileviz.py ./testfiles/hello-world-ascii

Summarize a GGUF model file:

    uv run ./gguf_summary.py ./testfiles/TinyStories-8x1K-Instruct-v0.1-F32.gguf

(`uv run testfiles/make_tiny_gguf.py` regenerates that test file.)

Show the parts of a GGUF file (header, metadata, tensor info, tensor data) and the byte range of each:

    uv run ./gguf_parts.py ./models/granite-embedding-30m
    uv run ./gguf_parts.py ./models/granite-embedding-30m --part metadata --key tokenizer
    uv run ./gguf_parts.py ./models/granite-embedding-30m --part tensors --key blk.0 --hex 32

Show the parts of an ONNX file (model fields, graph inputs/outputs, nodes, initializers) and the byte range of each:

    uv run ./onnx_parts.py ./models/microsoft--layoutlmv3-base.onnx
    uv run ./onnx_parts.py ./models/microsoft--layoutlmv3-base.onnx --part layout
    uv run ./onnx_parts.py ./models/microsoft--layoutlmv3-base.onnx --part initializers --key encoder.layer.0. --hex 32

# Requirements

uv https://docs.astral.sh/uv/getting-started/installation/



# Goals

Illustrate common LLM filetypes.

## Common LLM File Formats

- GGUF: The standard for local inference on consumer hardware (CPUs/GPUs). It supports quantization and is used by tools like llama.cpp, Ollama, and LM Studio. 
- Safetensors: The standard for production and GPU inference (e.g., vLLM, PyTorch). It is designed for secure, fast loading of full-precision or FP8 weights.

- PyTorch (.pt, .pth): Native format for models trained with PyTorch, often used during development and fine-tuning. 

- TensorFlow (.pb, .h5, .tflite): Formats for TensorFlow/Keras models, with .tflite optimized for mobile and edge devices. 

- ONNX (.onnx): An interchange format allowing models to run across different frameworks and hardware without framework-specific dependencies. 

- Quantized Formats (.gptq, .awq, .exl2): Optimized variants of model weights for efficient GPU inference with reduced memory usage.

Some references:
    https://huggingface.co/blog/ngxson/common-ai-model-formats

### GGUF

[gguf spec]: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md


# Searching for models on hugging face

Update parameters directly in the URL. To find all models created by microsoft that have an ONNX format in their repository, use query parameters "author=microsoft&library=onnx"
Example full URL: https://huggingface.co/models?author=microsoft&library=onnx

