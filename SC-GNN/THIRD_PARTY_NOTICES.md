# Third-party notices

## GRIT

`src/scgnn/grit_port.py` is a port of code from https://github.com/LiamMa/GRIT
(commit 6c988ea600a606fbb49a2246c64a2d37396b3ab5), changed and extended by the
authors of this repository. The original code has the following licence:

```
MIT License

Copyright (c) 2023 Liheng Ma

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

## Rewiring methods

`src/scgnn/rewiring.py` contains our own implementations that follow the
algorithms in https://github.com/kedar2/FoSR and
https://github.com/jctops/understanding-oversquashing. They are not used in the
experiments that the paper reports in its tables.
