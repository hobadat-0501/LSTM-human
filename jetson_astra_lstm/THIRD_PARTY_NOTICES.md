# Third-party components

This deployment contains or uses the following external components:

## MobileNet-SSD Caffe detector

- Source: [chuanqi305/MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD)
- Files: `weights/MobileNetSSD_deploy.prototxt` and
  `weights/MobileNetSSD_deploy.caffemodel`
- The upstream repository and its license are the authoritative source for
  the detector model. The SHA-256 and byte size are recorded in
  `runtime_manifest.json`.

## Orbbec Astra S OpenNI2

- Source/runtime: [Orbbec OpenNI SDK](https://github.com/orbbec/OpenNI_SDK)
- The Astra S is an OpenNI legacy device. Install the matching OpenNI2
  runtime, device driver, and Python binding on the Jetson separately; these
  binaries are not redistributed in this repository.

## PyTorch and OpenCV

The runtime uses the NVIDIA Jetson-compatible PyTorch wheel and the OpenCV
package supplied by JetPack/Ubuntu. Their respective licenses remain with
their upstream projects.
