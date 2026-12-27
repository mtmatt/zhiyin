#!/bin/sh
# Register 知音 with IBus (writes its component file, which needs root),
# or remove it. Then: ibus restart, and add 知音 (Chinese) in the IBus
# preferences or your desktop's input sources.
#
# Needs: ibus, python3 with gi (python3-gi / gir1.2-ibus-1.0), and the ranking
# daemon's virtual environment (.venv with llama-cpp-python; see ime/README.md).
#
# Usage: ime/linux/ibus/install.sh install|uninstall
set -eu

here=$(cd "$(dirname "$0")" && pwd)
dir=/usr/share/ibus/component
xml=$dir/zhiyin.xml

case "${1:-}" in
install)
    python3 -c 'import gi; gi.require_version("IBus", "1.0")' 2>/dev/null \
        || { echo "python3 cannot import IBus from gi: install python3-gi and gir1.2-ibus-1.0" >&2; exit 1; }
    tmp=$(mktemp)
    cat > "$tmp" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<component>
    <name>org.freedesktop.IBus.Zhiyin</name>
    <description>知音</description>
    <exec>/usr/bin/env python3 $here/ibus_zhiyin.py --ibus</exec>
    <version>0.3.2</version>
    <author>zhiyin</author>
    <license>MIT</license>
    <homepage>https://github.com/mtmatt/zhiyin</homepage>
    <textdomain>zhiyin</textdomain>
    <engines>
        <engine>
            <name>zhiyin</name>
            <language>zh_TW</language>
            <license>MIT</license>
            <author>zhiyin</author>
            <layout>us</layout>
            <longname>知音</longname>
            <description>知音：每個字只打第一個注音，依前後文排序</description>
            <rank>0</rank>
            <symbol>知</symbol>
            <icon>$here/zhiyin.png</icon>
        </engine>
    </engines>
</component>
EOF
    sudo install -m 0644 "$tmp" "$xml"
    rm -f "$tmp"
    echo "installed $xml; now run: ibus restart"
    ;;
uninstall)
    sudo rm -f "$xml"
    echo "removed $xml; now run: ibus restart"
    ;;
*)
    echo "usage: $0 install|uninstall" >&2
    exit 2
    ;;
esac
