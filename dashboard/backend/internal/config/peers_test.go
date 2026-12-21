package config

import "testing"

func TestPeerConfigOrigins(t *testing.T) {
	cfg := Default()
	cfg.Peers = []Peer{{Name: "Lab-1", URL: "http://localhost:8888/"}, {Name: "Lab_2", URL: "https://[::1]:9000"}}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	urls, _ := cfg.PeerEndpoints()
	if lab := urls["Lab-1"]; lab.String() != "http://localhost:8888" {
		t.Fatalf("unexpected peer origin: %s", lab.String())
	}
	for _, endpoint := range []string{
		"ftp://localhost", "//localhost", "/api/runs", "http://", "http://localhost:bad",
		"https://alice:secret@localhost", "http://localhost/api", "http://localhost/%2f",
		"http://localhost?x=1", "http://localhost#fragment", "http://localhost?", "http://localhost#",
	} {
		cfg.Peers = []Peer{{Name: "test", URL: endpoint}}
		if err := cfg.Validate(); err == nil {
			t.Errorf("accepted unexpected peer URL %q", endpoint)
		}
	}
	for _, peers := range [][]Peer{
		{{Name: "a/b", URL: "http://localhost"}},
		{{Name: "a", URL: "http://localhost"}, {Name: "a", URL: "http://localhost:88"}},
		make([]Peer, maxPeers+1),
	} {
		cfg.Peers = peers
		if err := cfg.Validate(); err == nil {
			t.Errorf("accepted unexpected peers: %+v", peers)
		}
	}
}
