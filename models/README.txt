模型目录
========

程序需要 skyseg_fp16.onnx 才能使用离线 AI 天空识别。

源码压缩包为了减小体积，不附带该 88 MB 文件。执行项目根目录中的
build.ps1 时，脚本会自动下载模型，并使用以下 SHA-256 校验：

74D87F4A69378A610A6BE662F859C38CFBDFDD75FF74BBFC54842965ED6FC9F7

已经解压过完整 EXE 的用户，也可以把：
_internal\models\skyseg_fp16.onnx

复制到源码目录的：
models\skyseg_fp16.onnx

模型许可说明见项目根目录 MODEL_LICENSE.txt。
