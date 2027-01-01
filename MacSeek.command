#!/bin/sh
# Double-click in Finder to start MacSeek and open the chat page. Close the window to stop it.
OPEN=1 exec "$(dirname "$0")/tools/serve.sh"
