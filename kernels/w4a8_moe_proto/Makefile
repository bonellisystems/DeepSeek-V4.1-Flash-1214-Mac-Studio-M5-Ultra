CXX := clang++
CXXFLAGS := -O3 -std=c++20 -fobjc-arc -framework Foundation -framework Metal
METAL := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib

.PHONY: all run clean

all: w4a8_moe_proto w4a8_moe.metallib

w4a8_moe.air: w4a8_moe.metal
	$(METAL) -std=metal4.0 -O3 -c w4a8_moe.metal -o w4a8_moe.air

w4a8_moe.metallib: w4a8_moe.air
	$(METALLIB) w4a8_moe.air -o w4a8_moe.metallib

w4a8_moe_proto: main.mm
	$(CXX) $(CXXFLAGS) main.mm -o w4a8_moe_proto

run: all
	./w4a8_moe_proto ./w4a8_moe.metallib

clean:
	rm -f w4a8_moe.air w4a8_moe.metallib w4a8_moe_proto
