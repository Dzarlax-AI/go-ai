package transport

import (
	"encoding/base64"
	"strings"
	"unicode"
	"unicode/utf8"

	ai "github.com/Dzarlax-AI/go-ai"
)

// MaxFiles is the most files one request may carry.
const MaxFiles = 8

const maxFileName = 255

// PDF is the only document type.
const PDF = "application/pdf"

var fileMIME = map[string]bool{PDF: true, "audio/mpeg": true, "audio/wav": true, "video/mp4": true, "video/webm": true}

// IsAudio reports whether f is a recording.
func IsAudio(f ai.File) bool { return strings.HasPrefix(f.MIME, "audio/") }

// IsVideo reports whether f is a video.
func IsVideo(f ai.File) bool { return strings.HasPrefix(f.MIME, "video/") }

// FileName returns the name of a PDF, which some APIs require.
func FileName(f ai.File) string {
	if f.Name != "" {
		return f.Name
	}
	return "document.pdf"
}

// FileURL is the data: URL form of a file.
func FileURL(f ai.File) string {
	return "data:" + f.MIME + ";base64," + base64.StdEncoding.EncodeToString(f.Data)
}

func validFiles(files []ai.File) bool {
	for _, f := range files {
		if !fileMIME[f.MIME] || len(f.Data) == 0 || len(f.Name) > maxFileName || !utf8.ValidString(f.Name) || strings.ContainsFunc(f.Name, unicode.IsControl) {
			return false
		}
	}
	return len(files) <= MaxFiles
}

// fits reports whether attachments can fit the request cap, before they are encoded.
func fits(images []ai.Image, files []ai.File, size *int) bool {
	for _, img := range images {
		*size += base64.StdEncoding.EncodedLen(len(img.Data))
	}
	for _, f := range files {
		*size += base64.StdEncoding.EncodedLen(len(f.Data))
	}
	return *size <= MaxRequest
}

// Media lists the attachments a provider accepts besides images on user messages.
type Media struct {
	PDF, Audio, Video bool
	// Results accepts images, and PDF if it is set, in tool results, NoResultGIF without GIF.
	Results, NoResultGIF bool
}

// Check returns an "unsupported" error if messages carry something else.
func (m Media) Check(provider string, messages []ai.Message) error {
	for _, msg := range messages {
		for _, f := range msg.Files {
			if IsAudio(f) && !m.Audio || IsVideo(f) && !m.Video || f.MIME == PDF && !m.PDF {
				return Unsupported(provider)
			}
		}
		if r := msg.ToolResult; r != nil && len(r.Images)+len(r.Files) > 0 {
			if !m.Results {
				return Unsupported(provider)
			}
			for _, img := range r.Images {
				if m.NoResultGIF && img.MIME == "image/gif" {
					return Unsupported(provider)
				}
			}
			for _, f := range r.Files {
				if f.MIME != PDF || !m.PDF {
					return Unsupported(provider)
				}
			}
		}
	}
	return nil
}
