#!/bin/bash
# Look up which LDAP user owns a given API token.
# Usage: ./token-lookup.sh < token
# Prints "true <uid>" on a match, "false" otherwise.

set -euo pipefail

# --- Configuration (edit for your environment) -------------------------------
LDAP_URI="ldapi:///"                         # LDAP URI (local Unix socket)
BIND_DN="cn=lookup,dc=example,dc=com"        # service account DN
BIND_CRED_FILE=".secrets/lookup.cred"        # bind credential file (keep out of VCS)
BASE_DN="ou=Users,dc=example,dc=com"         # search base
TOKEN_ATTR="userApiToken"                    # attribute holding the API token
# ------------------------------------------------------------------------------

# Read the API token from stdin
IFS= read -r SECRET || {
    echo "Missing token" >&2
    exit 1
}

# Pass the token via a temp file to keep it out of the process list.
tmpfile=$(mktemp)
trap 'rm -f "$tmpfile"' EXIT

printf '%s\n' "$SECRET" > "$tmpfile"
unset SECRET

# Query LDAP
result=$(
    ldapsearch -x -LLL -o ldif-wrap=no \
        -H "$LDAP_URI" \
        -D "$BIND_DN" \
        -y "$BIND_CRED_FILE" \
        -b "$BASE_DN" \
        -f "$tmpfile" "($TOKEN_ATTR=%s)" \
        dn uid
)

# Parse ldap result and outputs it in appropriate format
username=$(printf '%s\n' "$result" | awk -F': ' '$1 == "uid" { print $2; exit }')

if [[ -n "$username" ]]; then
    printf 'true %s\n' "$username"
else
    printf 'false\n'
fi