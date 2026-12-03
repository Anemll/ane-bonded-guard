CC     := xcrun clang
SWIFTC := xcrun swiftc

all: bin/ane_bonded_warmup bin/ane_mode2_probe

bin:
	mkdir -p bin

bin/ane_bonded_warmup: src/ane_bonded_warmup.m | bin
	$(CC) -O2 -fobjc-arc -framework Foundation -framework IOSurface -o $@ $<

bin/ane_mode2_probe: src/ane_mode2_probe.swift | bin
	$(SWIFTC) -O -o $@ $<

clean:
	rm -rf bin/ane_bonded_warmup bin/ane_mode2_probe

.PHONY: all clean
