#!/bin/bash
# Build librealsense (with Python 3 bindings) on the Jetson Nano (L4T R32.7.1, Ubuntu 18.04, Python 3.6).
# RSUSB backend: no kernel patch needed. Runs detached; progress in ~/rs_build/build.log, last line of
# ~/rs_build/STATE says where it is (DEPS / CLONE / CMAKE / MAKE / INSTALL / DONE / FAILED <step>).
# Start: nohup bash ~/rs_build/rs_build.sh > ~/rs_build/build.log 2>&1 &
TAG=v2.54.2            # D405 needs 2.50+; 2.54.2 still builds with cmake 3.10 / gcc 7
W=$HOME/rs_build
mkdir -p $W
cd $W
step() { echo "$1 $(date '+%m-%d %H:%M:%S')" >> $W/STATE; echo "==== $1 $(date)"; }
fail() { step "FAILED $1"; exit 1; }

step DEPS
sudo -n apt-get update || fail apt-update
sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  build-essential cmake git pkg-config libssl-dev libusb-1.0-0-dev libudev-dev python3-dev \
  libgtk-3-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev v4l-utils || fail apt-install

step CLONE
if [ ! -d librealsense ]; then
  git clone --depth 1 -b $TAG https://github.com/IntelRealSense/librealsense.git || fail clone
fi
cd librealsense
sudo -n cp config/99-realsense-libusb.rules /etc/udev/rules.d/ || fail udev
sudo -n udevadm control --reload-rules && sudo -n udevadm trigger

step CMAKE
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS:bool=true \
  -DPYTHON_EXECUTABLE=/usr/bin/python3 -DBUILD_EXAMPLES=true -DBUILD_GRAPHICAL_EXAMPLES=true \
  -DBUILD_WITH_CUDA=false -DCHECK_FOR_UPDATES=false || fail cmake

step MAKE
make -j3 || fail make       # 4 GB RAM: -j3 keeps memory under control

step INSTALL
sudo -n make install || fail install
sudo -n ldconfig
PYDIR=$(python3 -c "import site; print(site.getsitepackages()[0])")
echo "python site dir: $PYDIR"
ls -l /usr/local/lib/python3*/site-packages /usr/local/lib/python3*/dist-packages 2>/dev/null | grep -i realsense
find /usr/local/lib /usr/lib -name "pyrealsense2*" 2>/dev/null

step DONE
