// Tell Metro to bundle .onnx as an asset so `require('./model.onnx')` works.
const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

config.resolver.assetExts = [
  ...config.resolver.assetExts.filter((ext) => ext !== 'onnx'),
  'onnx',
];

module.exports = config;
