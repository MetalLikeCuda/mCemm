#!/bin/bash

cmake -B build && make -C build

mCemm_VERSION="0.1"

if [ "$EUID" -ne 0 ]; then
  echo "Please run as root or use sudo"
  exit
fi

BUILD_DIR="build"
if [ ! -d "$BUILD_DIR" ]; then
  echo "Build directory '$BUILD_DIR' not found. Run \
'cmake -B $BUILD_DIR && make -C $BUILD_DIR' first."
  exit 1
fi

install_dir="/usr/local/Cellar/mCemm/$mCemm_VERSION"

cmake --install "$BUILD_DIR" --prefix "$install_dir" \
    --strip

if [ -d "include" ]; then
  if [ -d "$install_dir/include/mCemm" ]; then
    rm -rf "$install_dir/include/mCemm"
  fi
  mkdir -p "$install_dir/include"
  cp -r "include" "$install_dir/include/mCemm"
fi

if [ -f "README.md" ]; then
  cp "README.md" "$install_dir/"
fi

if [ -L "/usr/local/bin/mCemm" ]; then
  rm "/usr/local/bin/mCemm"
fi
ln -s "$install_dir/bin/mCemm" "/usr/local/bin/mCemm"

if [ -L "/usr/local/lib/libmCemm.dylib" ]; then
  rm "/usr/local/lib/libmCemm.dylib"
fi
ln -s "$install_dir/lib/libmCemm.dylib" \
    "/usr/local/lib/libmCemm.dylib"

echo "Installation complete!"
