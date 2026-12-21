package config

import (
	"fmt"
	"net/url"
	"regexp"
	"strings"
)

const maxPeers = 8

var peerName = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$`)

type Peer struct {
	Name string `json:"name"`
	URL  string `json:"url"`
}

// PeerEndpoints validates server-owned peers and returns only their HTTP(S) origins.
func (c Config) PeerEndpoints() (map[string]url.URL, error) {
	if len(c.Peers) > maxPeers {
		return nil, fmt.Errorf("peers accepts at most %d entries", maxPeers)
	}
	endpoints := make(map[string]url.URL, len(c.Peers))
	for i, peer := range c.Peers {
		if !peerName.MatchString(peer.Name) {
			return nil, fmt.Errorf("peers[%d].name must be an ASCII identifier of 1-32 characters", i)
		}
		if _, exists := endpoints[peer.Name]; exists {
			return nil, fmt.Errorf("peers[%d].name is duplicated", i)
		}
		origin, err := url.Parse(peer.URL)
		if err != nil || len(peer.URL) > 2048 || strings.ContainsAny(peer.URL, "?#") ||
			(origin.Scheme != "http" && origin.Scheme != "https") || origin.Hostname() == "" ||
			origin.User != nil || (origin.EscapedPath() != "" && origin.EscapedPath() != "/") {
			return nil, fmt.Errorf("peers[%d].url must be an HTTP(S) origin without credentials, path, query or fragment", i)
		}
		endpoints[peer.Name] = url.URL{Scheme: origin.Scheme, Host: origin.Host}
	}
	return endpoints, nil
}
