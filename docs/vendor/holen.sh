#!/bin/sh
# Lädt ONNX Runtime Web in diesen Ordner (einmalig ausführen, braucht Node/npm).
# Ohne diese Dateien lädt die Website ONNX Runtime automatisch aus dem Internet (jsDelivr).
set -e
cd "$(dirname "$0")"
VERSION=1.20.1
npm pack onnxruntime-web@$VERSION >/dev/null
tar -xzf onnxruntime-web-$VERSION.tgz
cp package/dist/ort.min.js package/dist/ort-wasm*.wasm package/dist/ort-wasm*.mjs . 2>/dev/null || true
cp package/LICENSE LICENSE-onnxruntime-web.txt 2>/dev/null || true
rm -rf package onnxruntime-web-$VERSION.tgz
echo "Fertig: ONNX Runtime Web $VERSION liegt in docs/vendor/"
