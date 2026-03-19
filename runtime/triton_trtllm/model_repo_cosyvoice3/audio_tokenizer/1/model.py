# Copyright 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[5]
_MATCHA_ROOT = _REPO_ROOT / "third_party" / "Matcha-TTS"
for _path in (str(_REPO_ROOT), str(_MATCHA_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.dlpack import to_dlpack
import whisper

import triton_python_backend_utils as pb_utils

from cosyvoice.utils.onnx import SpeechTokenExtractor

torch.set_num_threads(1)


class TritonPythonModel:
    """Triton Python model for audio tokenization.

    This model takes reference audio input and extracts semantic tokens
    using s3tokenizer.
    """

    def initialize(self, args):
        """Initialize the model.

        Args:
            args: Dictionary containing model configuration
        """
        # Parse model parameters
        parameters = json.loads(args['model_config'])['parameters']
        model_params = {k: v["string_value"] for k, v in parameters.items()}

        self.device = torch.device("cuda")
        model_path = os.path.join(model_params["model_dir"], "speech_tokenizer_v3.batch.onnx")
        self.audio_tokenizer = SpeechTokenExtractor(model_path=model_path)

    def execute(self, requests):
        """Execute inference on the batched requests."""
        feats = []
        feat_lens = []

        # Process each request in batch
        for req_idx, request in enumerate(requests):
            # Extract input tensors
            wav_array = pb_utils.get_input_tensor_by_name(
                request, "reference_wav").as_numpy()
            wav_len = pb_utils.get_input_tensor_by_name(
                request, "reference_wav_len").as_numpy().item()

            wav_array = torch.from_numpy(wav_array).to(self.device)
            # Prepare inputs
            wav = wav_array[:, :wav_len].squeeze(0)
            feat = whisper.log_mel_spectrogram(wav, n_mels=128).squeeze(0).transpose(0, 1)
            feats.append(feat)
            feat_lens.append(feat.size(0))

        feats = pad_sequence(feats, batch_first=True, padding_value=0)
        feat_lens = torch.tensor(feat_lens, dtype=torch.int32)
        codes, codes_lens = self.audio_tokenizer.inference(feats, feat_lens, self.device)

        responses = []
        for i in range(len(requests)):
            prompt_speech_tokens = codes[i, :codes_lens[i].item()].cpu()
            prompt_speech_tokens_tensor = pb_utils.Tensor.from_dlpack(
                "prompt_speech_tokens", to_dlpack(prompt_speech_tokens))
            inference_response = pb_utils.InferenceResponse(
                output_tensors=[prompt_speech_tokens_tensor])
            responses.append(inference_response)

        return responses
