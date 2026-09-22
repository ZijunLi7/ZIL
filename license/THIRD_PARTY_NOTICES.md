# Third-party notices

ZIL is a mixed-license research candidate. ZIL-original code is licensed under
[Apache-2.0](LICENSE); incorporated third-party code keeps its applicable license
and copyright notices.

## Main components

Official repository licenses checked on 2026-09-08:

| Component | Use in ZIL | Official source-code license |
| --- | --- | --- |
| [VGGT](https://github.com/facebookresearch/vggt) | Camera head and pose utilities in `zil/models/layers/camera_head.py` and `zil/models/vggt/` | [VGGT License v1](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt), including its Acceptable Use Policy. Full agreement [below](#vggt-license). Files with separate upstream headers retain those licenses. |
| [Pi3](https://github.com/yyfz/Pi3) | Inherited model implementation and utilities, adapted through Pi3 | Current repository: [BSD-3-Clause](https://github.com/yyfz/Pi3/blob/main/LICENSE). ZIL's imported snapshot has different historical terms; see the [snapshot note](#pi3-source-license). |
| [Naver / CroCo](https://github.com/naver/croco) | PyTorch RoPE2D in `zil/models/layers/pos_embed.py`, inherited through Pi3 | [CC BY-NC-SA 4.0](https://github.com/naver/croco/blob/5d4dbc920b4cc0dac66bef0ce6876b58f1c82deb/LICENSE), also stated in the [source-file header](https://github.com/naver/croco/blob/5d4dbc920b4cc0dac66bef0ce6876b58f1c82deb/models/pos_embed.py). Non-commercial; attribution and applicable ShareAlike terms apply. |
| [Utonia](https://github.com/Pointcept/Utonia) | Point encoder, structures, serialization and transforms in `zil/models/utonia/` | [Apache-2.0](https://github.com/Pointcept/Utonia/blob/main/LICENSE) for code; embedded third-party portions retain their notices below. |

The retained code was rehomed and reduced to the ZIL training and inference dependency closure.
Source-file copyright and modification notices are preserved. Repository-wide
license labels do not override differently licensed files.

## Other incorporated code

- DINO/DINOv2, timm-derived layers and the OpenMMLab registry: Apache-2.0.
  Meta, Ross Wightman and OpenMMLab attribution is retained in the source.
- O-CNN, numpy-hilbert-curve and PointNet++ portions in Utonia: MIT;
  [copyright and permission notices](#mit-notices) are reproduced below.
- PyTorch3D-derived rotation utilities: [BSD terms](#pytorch3d-license),
  alongside applicable VGGT terms.
- DiT-derived `modulate` in the camera head: [CC BY-NC 4.0](#cc-by-nc-40).

## Model weights

Code and pretrained weights have separate terms. The ZIL inference checkpoint
retains weights from [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) and
[Utonia](https://huggingface.co/Pointcept/Utonia), whose model cards identify
**CC BY-NC 4.0**. The ZIL rightsholder provides ZIL-authored contributions to
the checkpoint under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Use, sharing, and adaptation of the checkpoint must remain non-commercial and
satisfy the applicable attribution and modification-notice conditions. The
terms of retained upstream weights are not changed by conversion to SafeTensors.

The ZIL runtime incorporates VGGT source governed by the separate
[VGGT License v1 and Acceptable Use Policy](#vggt-license), reproduced below.
The checkpoint is distributed separately from the source code. Dataset licenses
and externally installed packages retain their own terms.

## License notices

Apache-2.0 is reproduced in [LICENSE](LICENSE) in this directory. Other notices and
required agreement copies follow.

<a id="pi3-source-license"></a>

### Pi3

The [current Pi3 repository](https://github.com/yyfz/Pi3/blob/main/LICENSE) uses
BSD-3-Clause. ZIL was derived from
[Pi3 snapshot `87a0daf`](https://github.com/yyfz/Pi3/blob/87a0daf9ca4c0f09f8eabaa976f68f078c844eab/LICENSE),
whose license is headed “Pi3 for non-commercial purposes”. We preserve that
snapshot's notice here; the current BSD label is not a claim of relicensing
the older imported code. Independently authored ZIL additions are distinct
from the Pi3-derived portions.

<details>
<summary>Imported Pi3 snapshot — original notice</summary>

```text
Pi3 for non-commercial purposes

Copyright (c) 2025 the authors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>

<details>
<summary>Current upstream Pi3 — BSD-3-Clause reference</summary>

```text
Copyright (c) 2025, the authors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>

<a id="vggt-license"></a>

### VGGT

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
The retained VGGT portions were adapted from
[revision `44b3afb`](https://github.com/facebookresearch/vggt/blob/44b3afbd1869d8bde4894dd8ea1e293112dd5eba/LICENSE.txt).
Its agreement matches the current repository license checked above.

<details>
<summary>VGGT License v1 and Acceptable Use Policy — full text</summary>

```text
VGGT License

v1 Last Updated: July 29, 2025

“Acceptable Use Policy” means the Acceptable Use Policy, applicable to Research Materials, that is incorporated into this Agreement.

“Agreement” means the terms and conditions for use, reproduction, distribution and modification of the Research Materials set forth herein.


“Documentation” means the specifications, manuals and documentation accompanying 
Research Materials distributed by Meta.


“Licensee” or “you” means you, or your employer or any other person or entity (if you are entering into this Agreement on such person or entity’s behalf), of the age required under applicable laws, rules or regulations to provide legal consent and that has legal authority to bind your employer or such other person or entity if you are entering in this Agreement on their behalf.

“Meta” or “we” means Meta Platforms Ireland Limited (if you are located in or, if you are an entity, your principal place of business is in the EEA or Switzerland) and Meta Platforms, Inc. (if you are located outside of the EEA or Switzerland).
“Research Materials” means, collectively, Documentation and the models, software and algorithms, including machine-learning model code, trained model weights, inference-enabling code, training-enabling code, fine-tuning enabling code, demonstration materials and other elements of the foregoing distributed by Meta and made available under this Agreement.

By clicking “I Accept” below or by using or distributing any portion or element of the Research Materials, you agree to be bound by this Agreement.


1. License Rights and Redistribution.


a. Grant of Rights. You are granted a non-exclusive, worldwide, non-transferable and royalty-free limited license under Meta’s intellectual property or other rights owned by Meta embodied in the Research Materials to use, reproduce, distribute, copy, create derivative works of, and make modifications to the Research Materials.  
 
b. Redistribution and Use.  


i. Distribution of Research Materials, and any derivative works thereof, are subject to the terms of this Agreement. If you distribute or make the Research Materials, or any derivative works thereof, available to a third party, you may only do so under the terms of this Agreement. You shall also provide a copy of this Agreement to such third party.


ii.  If you submit for publication the results of research you perform on, using, or otherwise in connection with Research Materials, you must acknowledge the use of Research Materials in your publication.


iii. Your use of the Research Materials must comply with applicable laws and regulations (including Trade Control Laws) and adhere to the Acceptable Use Policy, which is hereby incorporated by reference into this Agreement.
2. User Support. Your  use of the Research Materials is done at your own discretion; Meta does not process any information nor provide any service in relation to such use.  Meta is under no obligation to provide any support services for the Research Materials. Any support provided is “as is”, “with all faults”, and without warranty of any kind.


3. Disclaimer of Warranty. UNLESS REQUIRED BY APPLICABLE LAW, THE RESEARCH MATERIALS AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN “AS IS” BASIS, WITHOUT WARRANTIES OF ANY KIND, AND META DISCLAIMS ALL WARRANTIES OF ANY KIND, BOTH EXPRESS AND IMPLIED, INCLUDING, WITHOUT LIMITATION, ANY WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. YOU ARE SOLELY RESPONSIBLE FOR DETERMINING THE APPROPRIATENESS OF USING OR REDISTRIBUTING THE RESEARCH MATERIALS AND ASSUME ANY RISKS ASSOCIATED WITH YOUR USE OF THE RESEARCH MATERIALS AND ANY OUTPUT AND RESULTS.
 
4. Limitation of Liability. IN NO EVENT WILL META OR ITS AFFILIATES BE LIABLE UNDER ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, TORT, NEGLIGENCE, PRODUCTS LIABILITY, OR OTHERWISE, ARISING OUT OF THIS AGREEMENT, FOR ANY LOST PROFITS OR ANY DIRECT OR INDIRECT, SPECIAL, CONSEQUENTIAL, INCIDENTAL, EXEMPLARY OR PUNITIVE DAMAGES, EVEN IF META OR ITS AFFILIATES HAVE BEEN ADVISED OF THE POSSIBILITY OF ANY OF THE FOREGOING.
 
5. Intellectual Property.


a. Subject to Meta’s ownership of Research Materials and derivatives made by or for Meta, with respect to any derivative works and modifications of the Research Materials that are made by you, as between you and Meta, you are and will be the owner of such derivative works and modifications.
 
b. If you institute litigation or other proceedings against Meta or any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the Research Materials, outputs or results, or any portion of any of the foregoing, constitutes infringement of intellectual property or other rights owned or licensable by you, then any licenses granted to you under this Agreement shall terminate as of the date such litigation or claim is filed or instituted. You will indemnify and hold harmless Meta from and against any claim by any third party arising out of or related to your use or distribution of the Research Materials.
 
6. Term and Termination. The term of this Agreement will commence upon your acceptance of this Agreement or access to the Research Materials and will continue in full force and effect until terminated in accordance with the terms and conditions herein. Meta may terminate this Agreement if you are in breach of any term or condition of this Agreement. Upon termination of this Agreement, you shall delete and cease use of the Research Materials. Sections 5, 6 and 9 shall survive the termination of this Agreement. 
 
7. Governing Law and Jurisdiction. This Agreement will be governed and construed under the laws of the State of California without regard to choice of law principles, and the UN Convention on Contracts for the International Sale of Goods does not apply to this Agreement. The courts of California shall have exclusive jurisdiction of any dispute arising out of this Agreement. 


8. Modifications and Amendments. Meta may modify this Agreement from time to time; provided that they are similar in spirit to the current version of the Agreement, but may differ in detail to address new problems or concerns. All such changes will be effective immediately. Your continued use of the Research Materials after any modification to this Agreement constitutes your agreement to such modification. Except as provided in this Agreement, no modification or addition to any provision of this Agreement will be binding unless it is in writing and signed by an authorized representative of both you and Meta.


Acceptable Use Policy 

Meta seeks to further understanding of new and existing research domains with the mission of advancing the state-of-the-art in artificial intelligence through open research for the benefit of all. 

As part of this mission, Meta makes certain research materials available for use in accordance with this Agreement (including the Acceptable Use Policy). Meta is committed to promoting the safe and responsible use of such research materials.  

Prohibited Uses

You agree you will not use, or allow others to use, Research Materials to:

 Violate the law or others’ rights, including to:
Engage in, promote, generate, contribute to, encourage, plan, incite, or further illegal or unlawful activity or content, such as:
Violence or terrorism
Exploitation or harm to children, including the solicitation, creation, acquisition, or dissemination of child exploitative content or failure to report Child Sexual Abuse Material
Human trafficking, exploitation, and sexual violence
The illegal distribution of information or materials to minors, including obscene materials, or failure to employ legally required age-gating in connection with such information or materials.
Sexual solicitation
Any other criminal activity

Engage in, promote, incite, or facilitate the harassment, abuse, threatening, or bullying of individuals or groups of individuals

Engage in, promote, incite, or facilitate discrimination or other unlawful or harmful conduct in the provision of employment, employment benefits, credit, housing, other economic benefits, or other essential goods and services

Engage in the unauthorized or unlicensed practice of any profession including, but not limited to, financial, legal, medical/health, or related professional practices

Collect, process, disclose, generate, or infer health, demographic, or other sensitive personal or private information about individuals without rights and consents required by applicable laws

Engage in or facilitate any action or generate any content that infringes, misappropriates, or otherwise violates any third-party rights, including the outputs or results of any technology using Research Materials

Create, generate, or facilitate the creation of malicious code, malware, computer viruses or do anything else that could disable, overburden, interfere with or impair the proper working, integrity, operation or appearance of a website or computer system

2. Engage in, promote, incite, facilitate, or assist in the planning or development of activities that present a risk of death or bodily harm to individuals, including use of research artifacts related to the following:

Military, warfare, nuclear industries or applications, espionage, use for materials or activities that are subject to the International Traffic Arms Regulations (ITAR) maintained by the United States Department of State

Guns and illegal weapons (including weapon development)

Illegal drugs and regulated/controlled substances
Operation of critical infrastructure, transportation technologies, or heavy machinery

Self-harm or harm to others, including suicide, cutting, and eating disorders
Any content intended to incite or promote violence, abuse, or any infliction of bodily harm to an individual

3. Intentionally deceive or mislead others, including use of Research Materials related to the following:

 Generating, promoting, or furthering fraud or the creation or promotion of disinformation
 Generating, promoting, or furthering defamatory content, including the creation of defamatory statements, images, or other content

Generating, promoting, or further distributing spam

 Impersonating another individual without consent, authorization, or legal right

Representing that outputs of research materials or outputs from technology using Research Materials are human-generated

Generating or facilitating false online engagement, including fake reviews and other means of fake online engagement

4. Fail to appropriately disclose to end users any known dangers of your Research Materials.
```

</details>

<a id="cc-by-nc-sa-40"></a>

### Naver / CroCo — CC BY-NC-SA 4.0

Copyright (C) 2022-present Naver Corporation. All rights reserved.
The RoPE2D implementation was inherited from
[Pi3's position-embedding module](https://github.com/yyfz/Pi3/blob/87a0daf9ca4c0f09f8eabaa976f68f078c844eab/pi3/models/layers/pos_embed.py)
and reduced to the inference-required PyTorch path.

License: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
[Full legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
The adapted Naver implementation remains under these terms.

<a id="utonia-license"></a>

### Utonia — Apache-2.0

Source: [Pointcept/Utonia revision `6113b827`](https://github.com/Pointcept/Utonia/tree/6113b827341c1e025068c1f3a2601f5de6d7637f).
Author attribution: Xiaoyang Wu, as retained in the source files.
The point encoder and supporting utilities were adapted for ZIL training and inference.
[Apache-2.0](LICENSE) applies to Utonia code, with the embedded notices below;
its pretrained weights have the separate license described above.

<a id="cc-by-nc-40"></a>

### DiT — CC BY-NC 4.0

The `modulate` helper identifies
[facebookresearch/DiT](https://github.com/facebookresearch/DiT/blob/796c29e532f47bba17c5b9c5eb39b9354b8b7c64/models.py)
as its source. Copyright (c) Meta Platforms, Inc. and affiliates.
The modified helper retains [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/);
[full legal code](https://creativecommons.org/licenses/by-nc/4.0/legalcode).
The same CC license is identified by the VGGT-1B and Utonia model cards for
their weights.

<a id="mit-notices"></a>

### Embedded MIT components

Sources: [O-CNN](https://github.com/microsoft/O-CNN),
[numpy-hilbert-curve](https://github.com/PrincetonLIPS/numpy-hilbert-curve),
[PointNet++](https://github.com/charlesq34/pointnet2).
These correspond to `serialization/z_order.py`, `serialization/hilbert.py`
and `NormalizeCoord` in Utonia's `transform.py`.

<details>
<summary>MIT copyright and permission notices</summary>

```text
THIRD-PARTY MIT LICENSE NOTICES
===============================

O-CNN
-----

The retained z_order.py file also carries:

Copyright (c) 2022 Peng-Shuai Wang <wangps@hotmail.com>
Written by Peng-Shuai Wang

Upstream repository license:

MIT License

Copyright (c) Microsoft Corporation. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


numpy-hilbert-curve
-------------------

MIT License

Copyright (c) 2020 Princeton Laboratory for Intelligent Probabilistic Systems

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


PointNet++
----------

PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.

Copyright (c) 2017, Geometric Computation Group of Stanford University

The MIT License (MIT)

Copyright (c) 2017 Charles R. Qi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>

<a id="pytorch3d-license"></a>

### PyTorch3D rotation utilities

The rotation utilities inherited through VGGT retain the following notice.

<details>
<summary>PyTorch3D BSD license — full text</summary>

```text
BSD License

For PyTorch3D software

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Meta nor the names of its contributors may be used to
   endorse or promote products derived from this software without specific
   prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>
