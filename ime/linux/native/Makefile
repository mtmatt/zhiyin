# Native C IBus engine & smoke test for 知音 (Zhiyin v1.0, zero Python).
#
# Links directly against libzhiyin_core.so and ibus-1.0 (GLib/GObject).
#
# Usage:
#   make                                  # builds ibus-engine-zhiyin + zhiyin.xml + smoke_test
#   make smoke_test                       # builds standalone C smoke test only
#   make install PREFIX=/opt/zhiyin       # installs binary + IBus component XML
#   make uninstall PREFIX=/opt/zhiyin

CC          ?= cc
PKG_CONFIG  ?= pkg-config
PREFIX      ?= /opt/zhiyin
LIBEXECDIR  ?= $(PREFIX)/libexec
LIBDIR      ?= $(PREFIX)/lib
DATADIR     ?= $(PREFIX)/share/zhiyin
IBUS_COMP   ?= /usr/share/ibus/component
VERSION     ?= 1.0.0

REPO_ROOT   ?= $(abspath ../../..)
ZY_INCDIR   ?= $(REPO_ROOT)/rust/zhiyin-core/include
ZY_LIBDIR   ?= $(REPO_ROOT)/rust/target/release

CFLAGS_BASE ?= -std=c11 -O2 -Wall -Wextra -Wpedantic -D_GNU_SOURCE -D_POSIX_C_SOURCE=200809L
IBUS_CFLAGS := $(shell $(PKG_CONFIG) --cflags ibus-1.0 2>/dev/null)
IBUS_LIBS   := $(shell $(PKG_CONFIG) --libs ibus-1.0 2>/dev/null)

RPATH_FLAGS := -Wl,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,$(LIBDIR)

.PHONY: all ibus smoke clean install uninstall

all: ibus zhiyin.xml smoke_test

ibus: ibus-engine-zhiyin

ibus-engine-zhiyin: ibus_zhiyin.c zhiyin_dachen.h $(ZY_INCDIR)/zhiyin_core.h
	@if [ -z "$(IBUS_LIBS)" ]; then \
		echo "error: ibus-1.0 development headers not found (install libibus-1.0-dev)" >&2; \
		exit 1; \
	fi
	$(CC) $(CFLAGS_BASE) -I$(ZY_INCDIR) $(IBUS_CFLAGS) \
		ibus_zhiyin.c -o $@ \
		-L$(ZY_LIBDIR) $(RPATH_FLAGS) -lzhiyin_core $(IBUS_LIBS) -lpthread -ldl

smoke_test: smoke_test.c zhiyin_dachen.h $(ZY_INCDIR)/zhiyin_core.h
	$(CC) $(CFLAGS_BASE) -I$(ZY_INCDIR) \
		smoke_test.c -o $@ \
		-L$(ZY_LIBDIR) $(RPATH_FLAGS) -lzhiyin_core -lpthread -ldl

zhiyin.xml: zhiyin.xml.in
	sed \
		-e 's|@LIBEXECDIR@|$(LIBEXECDIR)|g' \
		-e 's|@DATADIR@|$(DATADIR)|g' \
		-e 's|@VERSION@|$(VERSION)|g' \
		$< > $@

install: ibus-engine-zhiyin zhiyin.xml
	install -d "$(DESTDIR)$(LIBEXECDIR)" "$(DESTDIR)$(LIBDIR)" "$(DESTDIR)$(DATADIR)" "$(DESTDIR)$(IBUS_COMP)"
	install -m 0755 ibus-engine-zhiyin "$(DESTDIR)$(LIBEXECDIR)/ibus-engine-zhiyin"
	if [ -f "$(ZY_LIBDIR)/libzhiyin_core.so" ]; then \
		install -m 0755 "$(ZY_LIBDIR)/libzhiyin_core.so" "$(DESTDIR)$(LIBDIR)/libzhiyin_core.so"; \
	fi
	if [ -f "../ibus/zhiyin.png" ]; then \
		install -m 0644 "../ibus/zhiyin.png" "$(DESTDIR)$(DATADIR)/zhiyin.png"; \
	fi
	install -m 0644 zhiyin.xml "$(DESTDIR)$(IBUS_COMP)/zhiyin.xml"

uninstall:
	rm -f "$(DESTDIR)$(IBUS_COMP)/zhiyin.xml"
	rm -f "$(DESTDIR)$(LIBEXECDIR)/ibus-engine-zhiyin"

clean:
	rm -f ibus-engine-zhiyin smoke_test zhiyin.xml
