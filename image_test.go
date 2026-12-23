package enrichment

import (
	"bytes"
	"compress/zlib"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"io"
	"math"
	"sync"
	"testing"
	"time"
)

func solidImage(w, h int, c color.Color) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, c)
		}
	}
	return img
}

func splitImage(w, h int, topC, botC color.Color) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		c := topC
		if y >= h/2 {
			c = botC
		}
		for x := 0; x < w; x++ {
			img.Set(x, y, c)
		}
	}
	return img
}

func pngBytes(t *testing.T, img image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	return buf.Bytes()
}

func TestPixelFingerprintFixedDimension(t *testing.T) {
	vec := PixelFingerprint(splitImage(64, 64, color.White, color.Black))
	if len(vec) != Dims {
		t.Fatalf("pixel fingerprint dims = %d, want %d", len(vec), Dims)
	}
}

func TestPixelFingerprintDeterministic(t *testing.T) {
	img := splitImage(48, 48, color.RGBA{200, 30, 30, 255}, color.RGBA{20, 20, 90, 255})
	a := PixelFingerprint(img)
	b := PixelFingerprint(img)
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("pixel fingerprint not deterministic at %d: %v vs %v", i, a[i], b[i])
		}
	}
}

func TestPixelFingerprintNormalized(t *testing.T) {
	vec := PixelFingerprint(splitImage(40, 40, color.White, color.RGBA{10, 10, 10, 255}))
	var sumSq float64
	for _, v := range vec {
		sumSq += float64(v) * float64(v)
	}
	norm := math.Sqrt(sumSq)
	if math.Abs(norm-1.0) > 1e-5 {
		t.Fatalf("pixel fingerprint not L2-normalized: norm = %v, want 1.0", norm)
	}
}

func TestFingerprintWidthsDoNotImplySemanticCompatibility(t *testing.T) {
	imgVec := PixelFingerprint(solidImage(32, 32, color.White))
	txtVec := LexicalFingerprint("beach sky sand")
	if len(imgVec) != len(txtVec) {
		t.Fatalf("pixel fingerprint dims %d != lexical fingerprint dims %d", len(imgVec), len(txtVec))
	}
}

func TestPixelFingerprintSimilarStructureRanksHigher(t *testing.T) {
	query := PixelFingerprint(splitImage(64, 64, color.White, color.Black))
	near := PixelFingerprint(splitImage(64, 64, color.RGBA{240, 240, 240, 255}, color.RGBA{16, 16, 16, 255}))
	far := PixelFingerprint(solidImage(64, 64, color.RGBA{200, 30, 30, 255}))
	if cosine(query, near) <= cosine(query, far) {
		t.Fatalf("structurally-similar image did not rank higher: near=%v far=%v",
			cosine(query, near), cosine(query, far))
	}
}

func TestPixelFingerprintRejectsZeroArea(t *testing.T) {
	vec, err := PixelFingerprintContext(context.Background(), image.NewRGBA(image.Rect(0, 0, 0, 0)))
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("zero-area error = %v, want ErrNoImageData", err)
	}
	if vec != nil {
		t.Fatalf("zero-area image produced %d dimensions", len(vec))
	}
}

func TestPixelFingerprintReaderDecodesPNG(t *testing.T) {
	p := NewImageProvider(true)
	data := pngBytes(t, splitImage(32, 32, color.White, color.Black))
	vec, err := p.PixelFingerprintReader(context.Background(), bytes.NewReader(data))
	if err != nil {
		t.Fatalf("PixelFingerprintReader: %v", err)
	}
	if len(vec) != Dims {
		t.Fatalf("PixelFingerprintReader dims = %d, want %d", len(vec), Dims)
	}
	// Decoded-then-embedded must equal directly-embedded (same pixels).
	want := PixelFingerprint(splitImage(32, 32, color.White, color.Black))
	for i := range vec {
		if vec[i] != want[i] {
			t.Fatalf("reader path diverged from PixelFingerprint at %d", i)
		}
	}
}

func TestPixelFingerprintReaderUndecodableIsSentinel(t *testing.T) {
	p := NewImageProvider(true)
	_, err := p.PixelFingerprintReader(context.Background(), bytes.NewReader([]byte("not an image")))
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("EmbedImageReader error = %v, want errors.Is(err, ErrNoImageData)", err)
	}
	_, err = p.PixelFingerprintReader(context.Background(), bytes.NewReader(nil))
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("empty reader error = %v, want ErrNoImageData", err)
	}
	_, err = p.PixelFingerprintReader(context.Background(), errorReader{})
	if !errors.Is(err, errFixtureRead) {
		t.Fatalf("reader failure error = %v, want fixture error", err)
	}
}

var errFixtureRead = errors.New("fixture read failed")

type errorReader struct{}

func (errorReader) Read([]byte) (int, error) { return 0, errFixtureRead }

func FuzzEmbedImageReader(f *testing.F) {
	var seed bytes.Buffer
	if err := png.Encode(&seed, solidImage(1, 1, color.White)); err != nil {
		f.Fatal(err)
	}
	f.Add(seed.Bytes())
	f.Add([]byte("not an image"))

	p := NewImageProvider(true)
	f.Fuzz(func(t *testing.T, data []byte) {
		vec, err := p.PixelFingerprintReader(context.Background(), bytes.NewReader(data))
		if err != nil {
			return
		}
		if len(vec) != Dims {
			t.Fatalf("successful decode returned %d dimensions, want %d", len(vec), Dims)
		}
		assertFiniteVector(t, vec)
	})
}

func TestPixelFingerprintReaderNilReaderIsSentinel(t *testing.T) {
	p := NewImageProvider(true)
	_, err := p.PixelFingerprintReader(context.Background(), nil)
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("EmbedImageReader(nil) error = %v, want errors.Is(err, ErrNoImageData)", err)
	}
}

func TestPixelFingerprintReaderRejectsZeroDimensionHeader(t *testing.T) {
	p := NewImageProvider(true)
	zeroDims := []byte("GIF89a\x00\x00\x00\x00\x00\x00\x00")
	_, err := p.PixelFingerprintReader(context.Background(), bytes.NewReader(zeroDims))
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("EmbedImageReader error = %v, want errors.Is(err, ErrNoImageData)", err)
	}
}

func TestPixelFingerprintReaderRejectsTruncatedDecode(t *testing.T) {
	p := NewImageProvider(true)
	data := pngBytes(t, solidImage(64, 64, color.White))
	data = data[:len(data)/2]
	_, err := p.PixelFingerprintReader(context.Background(), bytes.NewReader(data))
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("truncated decode error = %v, want ErrNoImageData", err)
	}
}

func TestCheckDecodedDims(t *testing.T) {
	tests := []struct {
		name    string
		w, h    int
		wantErr bool
	}{
		{name: "typical preview", w: 1024, h: 768},
		{name: "at the pixel cap boundary", w: 8192, h: 2048}, // 8192*2048 == maxImagePixels
		{name: "just over the pixel cap", w: 8192, h: 2049, wantErr: true},
		{name: "just over the dimension cap", w: 8193, h: 1, wantErr: true},
		{name: "zero width", w: 0, h: 100, wantErr: true},
		{name: "zero height", w: 100, h: 0, wantErr: true},
		{name: "negative dimension", w: -1, h: 16, wantErr: true},
		{name: "int32-limit header must not overflow", w: math.MaxInt32, h: math.MaxInt32, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := checkDecodedDims(tt.w, tt.h)
			if (err != nil) != tt.wantErr {
				t.Fatalf("checkDecodedDims(%d, %d) error = %v, wantErr %v", tt.w, tt.h, err, tt.wantErr)
			}
		})
	}
}

func decodeBombPNG(t *testing.T, width, height uint32) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 1, 1))
	img.Set(0, 0, color.White)
	data := pngBytes(t, img)

	// PNG framing: 8-byte signature, then chunks of
	// [length(4)][type(4)][data(length)][crc(4)]. The first chunk is IHDR,
	// whose 13-byte payload is width(4) height(4) + 5 more fields.
	const sigLen = 8
	lengthOff := sigLen
	typeOff := sigLen + 4
	dataOff := sigLen + 8
	length := binary.BigEndian.Uint32(data[lengthOff : lengthOff+4])
	if string(data[typeOff:typeOff+4]) != "IHDR" || length != 13 {
		t.Fatalf("unexpected PNG framing while building decode-bomb fixture")
	}

	binary.BigEndian.PutUint32(data[dataOff:dataOff+4], width)
	binary.BigEndian.PutUint32(data[dataOff+4:dataOff+8], height)

	crcOff := dataOff + int(length)
	sum := crc32.ChecksumIEEE(data[typeOff : typeOff+4+int(length)])
	binary.BigEndian.PutUint32(data[crcOff:crcOff+4], sum)

	return data
}

func TestPixelFingerprintReaderRejectsDecodeBombDimensions(t *testing.T) {
	p := NewImageProvider(true)
	bomb := decodeBombPNG(t, 100000, 100000)
	_, err := p.PixelFingerprintReader(context.Background(), bytes.NewReader(bomb))
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("EmbedImageReader error = %v, want errors.Is(err, ErrNoImageData)", err)
	}
}

func TestPixelFingerprintReaderRejectsOversizedByteInput(t *testing.T) {
	p := NewImageProvider(true)
	huge := io.LimitReader(zeroReader{}, maxImageBytes+1)
	_, err := p.PixelFingerprintReader(context.Background(), huge)
	if !errors.Is(err, ErrNoImageData) {
		t.Fatalf("EmbedImageReader error = %v, want errors.Is(err, ErrNoImageData)", err)
	}
}

type zeroReader struct{}

func (zeroReader) Read(p []byte) (int, error) {
	for i := range p {
		p[i] = 0
	}
	return len(p), nil
}

func TestPixelFingerprintBatchPreservesOrder(t *testing.T) {
	p := NewImageProvider(true)
	a := pngBytes(t, solidImage(24, 24, color.White))
	b := pngBytes(t, solidImage(24, 24, color.Black))
	items := []BatchItem{
		{Key: "fp-a", Reader: bytes.NewReader(a)},
		{Key: "fp-b", Reader: bytes.NewReader(b)},
	}
	results, err := p.PixelFingerprintBatch(context.Background(), items)
	if err != nil {
		t.Fatalf("EmbedImageBatch: %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("results = %d, want 2", len(results))
	}
	if results[0].Key != "fp-a" || results[1].Key != "fp-b" {
		t.Fatalf("results out of order: %q, %q", results[0].Key, results[1].Key)
	}
	for _, r := range results {
		if r.Err != nil {
			t.Fatalf("item %q errored: %v", r.Key, r.Err)
		}
		if len(r.Vec) != Dims {
			t.Fatalf("item %q dims = %d, want %d", r.Key, len(r.Vec), Dims)
		}
	}
}

func TestPixelFingerprintBatchIsolatesPerItemDecodeError(t *testing.T) {
	p := NewImageProvider(true)
	good := pngBytes(t, solidImage(16, 16, color.White))
	items := []BatchItem{
		{Key: "bad", Reader: bytes.NewReader([]byte("corrupt"))},
		{Key: "good", Reader: bytes.NewReader(good)},
	}
	results, err := p.PixelFingerprintBatch(context.Background(), items)
	if err != nil {
		t.Fatalf("EmbedImageBatch returned batch error for a per-item failure: %v", err)
	}
	if !errors.Is(results[0].Err, ErrNoImageData) {
		t.Fatalf("bad item error = %v, want ErrNoImageData", results[0].Err)
	}
	if results[1].Err != nil || len(results[1].Vec) != Dims {
		t.Fatalf("good item after a bad one: err=%v dims=%d", results[1].Err, len(results[1].Vec))
	}
}

func TestPixelFingerprintBatchIsolatesNilReader(t *testing.T) {
	p := NewImageProvider(true)
	good := pngBytes(t, solidImage(16, 16, color.White))
	items := []BatchItem{
		{Key: "nil", Reader: nil},
		{Key: "good", Reader: bytes.NewReader(good)},
	}
	results, err := p.PixelFingerprintBatch(context.Background(), items)
	if err != nil {
		t.Fatalf("EmbedImageBatch returned batch error for a nil-reader item: %v", err)
	}
	if !errors.Is(results[0].Err, ErrNoImageData) {
		t.Fatalf("nil-reader item error = %v, want ErrNoImageData", results[0].Err)
	}
	if results[1].Err != nil || len(results[1].Vec) != Dims {
		t.Fatalf("good item after a nil-reader one: err=%v dims=%d", results[1].Err, len(results[1].Vec))
	}
}

func TestPixelFingerprintBatchHonorsCancellation(t *testing.T) {
	p := NewImageProvider(true)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	good := pngBytes(t, solidImage(16, 16, color.White))
	items := []BatchItem{{Key: "x", Reader: bytes.NewReader(good)}}
	results, err := p.PixelFingerprintBatch(ctx, items)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("EmbedImageBatch cancelled error = %v, want context.Canceled", err)
	}
	if len(results) != 0 {
		t.Fatalf("cancelled batch produced %d results, want 0", len(results))
	}
}

func TestPixelFingerprintBatchReportsCancellationDuringItsLastItem(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	provider := NewImageProvider(true)
	results, err := provider.PixelFingerprintBatch(ctx, []BatchItem{{
		Key: "last", Reader: &cancelAfterFirstRead{cancel: cancel},
	}})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("batch error = %v, want context.Canceled", err)
	}
	if len(results) != 1 || !errors.Is(results[0].Err, context.Canceled) {
		t.Fatalf("batch results = %+v, want one canceled item", results)
	}
}

func TestPixelFingerprintBatchRejectsOversizedCallBeforeIO(t *testing.T) {
	p := NewImageProvider(true)
	reader := &countingReader{Reader: bytes.NewReader(pngBytes(t, solidImage(1, 1, color.White)))}
	items := make([]BatchItem, MaxFingerprintBatchItems+1)
	for i := range items {
		items[i] = BatchItem{Key: "oversized", Reader: reader}
	}
	results, err := p.PixelFingerprintBatch(context.Background(), items)
	if !errors.Is(err, ErrFingerprintBatchTooLarge) {
		t.Fatalf("oversized batch error = %v, want ErrFingerprintBatchTooLarge", err)
	}
	if results != nil {
		t.Fatalf("oversized batch allocated %d results, want nil", len(results))
	}
	if reader.reads != 0 {
		t.Fatalf("oversized batch performed %d reads before rejection", reader.reads)
	}
}

func TestImageProviderKindAndAvailability(t *testing.T) {
	if ImageKindString != "pixel-fingerprint-v1" {
		t.Fatalf("ImageKindString = %q, want pixel fingerprint kind", ImageKindString)
	}
	if ImageKindString == KindString {
		t.Fatalf("image kind must differ from text kind %q so both coexist per Media", KindString)
	}
	if NewImageProvider(true).Available() {
		t.Fatal("enabled pixel hash provider advertised semantic availability")
	}
	if NewImageProvider(false).Available() {
		t.Fatal("disabled image provider reports available")
	}
	if !NewImageProvider(true).FingerprintsAvailable() {
		t.Fatal("enabled image provider reports fingerprints unavailable")
	}
	if (*ImageProvider)(nil).FingerprintsAvailable() {
		t.Fatal("nil image provider reports fingerprints available")
	}
}

func TestImageSemanticSeamsFailClosedWithoutReading(t *testing.T) {
	p := NewImageProvider(true)
	reader := &countingReader{Reader: bytes.NewReader(pngBytes(t, solidImage(1, 1, color.White)))}
	vec, err := p.EmbedImageReader(context.Background(), reader)
	if !errors.Is(err, ErrSemanticProviderUnavailable) {
		t.Fatalf("semantic reader error = %v, want ErrSemanticProviderUnavailable", err)
	}
	if vec != nil || reader.reads != 0 {
		t.Fatalf("semantic reader emitted vec=%v or consumed %d reads", vec != nil, reader.reads)
	}
	results, err := p.EmbedImageBatch(context.Background(), []BatchItem{{Key: "x", Reader: reader}})
	if !errors.Is(err, ErrSemanticProviderUnavailable) {
		t.Fatalf("semantic batch error = %v, want ErrSemanticProviderUnavailable", err)
	}
	if results != nil || reader.reads != 0 {
		t.Fatalf("semantic batch emitted results=%v or consumed %d reads", results != nil, reader.reads)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := p.EmbedImageReader(ctx, reader); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled semantic reader error = %v, want context.Canceled", err)
	}
	if _, err := p.EmbedImageBatch(ctx, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled semantic batch error = %v, want context.Canceled", err)
	}
}

type countingReader struct {
	io.Reader
	reads int
}

func (r *countingReader) Read(p []byte) (int, error) {
	r.reads++
	return r.Reader.Read(p)
}

func TestPixelFingerprintCancellationCheckpoint(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	img := &cancelOnFirstPixel{
		Image:  image.NewGray(image.Rect(0, 0, 8192, 2048)),
		cancel: cancel,
	}
	vec, err := PixelFingerprintContext(ctx, img)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("fingerprint cancellation error = %v, want context.Canceled", err)
	}
	if vec != nil {
		t.Fatalf("cancelled fingerprint emitted %d dimensions", len(vec))
	}
	if img.calls > pixelCancellationInterval {
		t.Fatalf("cancellation observed after %d pixels, limit %d", img.calls, pixelCancellationInterval)
	}
}

func TestPixelFingerprintReportsCancellationDuringFinalPixel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	img := &cancelOnFirstPixel{
		Image:  image.NewGray(image.Rect(0, 0, 1, 1)),
		cancel: cancel,
	}
	vec, err := PixelFingerprintContext(ctx, img)
	if !errors.Is(err, context.Canceled) || vec != nil {
		t.Fatalf("fingerprint returned %d dimensions and %v, want context.Canceled", len(vec), err)
	}
}

func BenchmarkPixelFingerprintReaderTallPNG(b *testing.B) {
	img := image.NewGray(image.Rect(0, 0, 1, 8192))
	var data bytes.Buffer
	if err := png.Encode(&data, img); err != nil {
		b.Fatal(err)
	}
	p := NewImageProvider(true)
	ctx := context.Background()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := p.PixelFingerprintReader(ctx, bytes.NewReader(data.Bytes())); err != nil {
			b.Fatal(err)
		}
	}
}

func TestPNGDecodeCancellationCheckpoint(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	reader := &cancelAfterFirstRead{cancel: cancel}
	const bitsPerPixel = 24
	row := make([]byte, 8192*bitsPerPixel/8)
	err := readPNGPixelBytes(ctx, reader, row, bitsPerPixel)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("decode cancellation error = %v, want context.Canceled", err)
	}
	const maxDecodeBytes = pixelCancellationInterval * bitsPerPixel / 8
	if reader.maxRead > maxDecodeBytes {
		t.Fatalf("decoder requested %d bytes, representing more than %d pixels", reader.maxRead, pixelCancellationInterval)
	}
	if reader.reads != 1 {
		t.Fatalf("decoder performed %d reads after cancellation, want 1", reader.reads)
	}
}

type cancelAfterFirstRead struct {
	cancel  context.CancelFunc
	maxRead int
	reads   int
}

func (r *cancelAfterFirstRead) Read(p []byte) (int, error) {
	r.reads++
	r.maxRead = max(r.maxRead, len(p))
	for i := range p {
		p[i] = 0
	}
	r.cancel()
	return len(p), nil
}

func TestPixelFingerprintPreflightCancellationAndNil(t *testing.T) {
	if _, err := PixelFingerprintContext(context.Background(), nil); !errors.Is(err, ErrNoImageData) {
		t.Fatalf("nil image error = %v, want ErrNoImageData", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	img := image.NewGray(image.Rect(0, 0, 1, 1))
	if _, err := PixelFingerprintContext(ctx, img); !errors.Is(err, context.Canceled) {
		t.Fatalf("pre-cancelled fingerprint error = %v, want context.Canceled", err)
	}
	if _, err := NewImageProvider(true).PixelFingerprintReader(ctx, bytes.NewReader(pngBytes(t, img))); !errors.Is(err, context.Canceled) {
		t.Fatalf("pre-cancelled reader error = %v, want context.Canceled", err)
	}
	reader := &contextReader{ctx: ctx, r: bytes.NewReader([]byte("x"))}
	if _, err := reader.Read(make([]byte, 1)); !errors.Is(err, context.Canceled) {
		t.Fatalf("context reader error = %v, want context.Canceled", err)
	}
}

func TestPixelFingerprintReaderCancellationClosesBlockedSource(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	reader := newBlockingReadCloser()
	errCh := make(chan error, 1)
	go func() {
		_, err := NewImageProvider(true).PixelFingerprintReader(ctx, reader)
		errCh <- err
	}()
	select {
	case <-reader.entered:
	case <-time.After(2 * time.Second):
		t.Fatal("reader did not enter blocked Read")
	}
	cancel()
	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("blocked reader cancellation error = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("cancellation did not close and unblock Reader")
	}
}

type blockingReadCloser struct {
	entered chan struct{}
	closed  chan struct{}
	once    sync.Once
}

func newBlockingReadCloser() *blockingReadCloser {
	return &blockingReadCloser{
		entered: make(chan struct{}),
		closed:  make(chan struct{}),
	}
}

func (r *blockingReadCloser) Read([]byte) (int, error) {
	r.once.Do(func() { close(r.entered) })
	<-r.closed
	return 0, errors.New("reader closed")
}

func (r *blockingReadCloser) Close() error {
	select {
	case <-r.closed:
	default:
		close(r.closed)
	}
	return nil
}

type cancelOnFirstPixel struct {
	image.Image
	cancel context.CancelFunc
	calls  int
}

func (i *cancelOnFirstPixel) At(x, y int) color.Color {
	i.calls++
	if i.calls == 1 {
		i.cancel()
	}
	return i.Image.At(x, y)
}

func TestPixelFingerprintReaderMatchesDecodedImage(t *testing.T) {
	p := NewImageProvider(true)
	dims := [][2]int{
		{1, 1},
		{7, 13},
		{17, 23},
		{37, 29},
	}

	// Stdlib png.Encode cases covering CT 0 (8, 16), CT 2 (8, 16), CT 3 (1, 2, 4, 8), CT 6 (8, 16).
	for _, d := range dims {
		w, h := d[0], d[1]
		cases := []struct {
			name string
			img  image.Image
		}{
			{name: "gray8", img: patternGray8(w, h)},
			{name: "gray16", img: patternGray16(w, h)},
			{name: "rgb8_opaque", img: patternRGBA8(w, h, true)},
			{name: "rgba8_alpha", img: patternNRGBA8(w, h)},
			{name: "rgb16_opaque", img: patternRGBA16(w, h, true)},
			{name: "rgba16_alpha", img: patternNRGBA16(w, h)},
			{name: "paletted_1bit", img: patternPaletted(w, h, 2, false)},
			{name: "paletted_2bit", img: patternPaletted(w, h, 4, false)},
			{name: "paletted_4bit", img: patternPaletted(w, h, 16, true)},
			{name: "paletted_8bit", img: patternPaletted(w, h, 256, true)},
		}
		for _, tc := range cases {
			t.Run(tc.name+"_"+dimLabel(w, h), func(t *testing.T) {
				data := pngBytes(t, tc.img)
				assertReaderMatchesDecode(t, p, data)
			})
		}
	}

	// Raw PNG cases for color types/bit depths that stdlib png.Encode does not emit:
	// CT 0 (1, 2, 4-bit, and 8-bit with tRNS), CT 2 (8-bit with tRNS), CT 4 (8, 16-bit).
	rawCases := []struct {
		name      string
		w, h      int
		colorType byte
		bitDepth  int
		trns      []byte
		rawRows   func(w, h int) [][]byte
	}{
		{
			name: "gray1", w: 19, h: 11, colorType: 0, bitDepth: 1,
			rawRows: func(w, h int) [][]byte { return packSubByteRows(w, h, 1, func(x, y int) byte { return byte((x + y) & 1) }) },
		},
		{
			name: "gray2", w: 17, h: 13, colorType: 0, bitDepth: 2,
			rawRows: func(w, h int) [][]byte { return packSubByteRows(w, h, 2, func(x, y int) byte { return byte((x*3 + y) & 3) }) },
		},
		{
			name: "gray4", w: 23, h: 17, colorType: 0, bitDepth: 4,
			rawRows: func(w, h int) [][]byte { return packSubByteRows(w, h, 4, func(x, y int) byte { return byte((x*5 + y*3) & 15) }) },
		},
		{
			name: "gray8_trns", w: 19, h: 13, colorType: 0, bitDepth: 8, trns: []byte{0x00, 0x2a},
			rawRows: func(w, h int) [][]byte {
				rows := make([][]byte, h)
				for y := range h {
					row := make([]byte, w)
					for x := range w {
						if (x+y)%5 == 0 {
							row[x] = 0x2a
						} else {
							row[x] = byte((x*17 + y*31) & 0xff)
						}
					}
					rows[y] = row
				}
				return rows
			},
		},
		{
			name: "rgb8_trns", w: 17, h: 19, colorType: 2, bitDepth: 8, trns: []byte{0x00, 0x10, 0x00, 0x20, 0x00, 0x30},
			rawRows: func(w, h int) [][]byte {
				rows := make([][]byte, h)
				for y := range h {
					row := make([]byte, w*3)
					for x := range w {
						if (x+y)%4 == 0 {
							row[x*3], row[x*3+1], row[x*3+2] = 0x10, 0x20, 0x30
						} else {
							row[x*3] = byte((x*13 + y*7) & 0xff)
							row[x*3+1] = byte((x*29 + y*11) & 0xff)
							row[x*3+2] = byte((x*43 + y*19) & 0xff)
						}
					}
					rows[y] = row
				}
				return rows
			},
		},
		{
			name: "gray_alpha8", w: 21, h: 15, colorType: 4, bitDepth: 8,
			rawRows: func(w, h int) [][]byte {
				rows := make([][]byte, h)
				for y := range h {
					row := make([]byte, w*2)
					for x := range w {
						row[x*2] = byte((x*19 + y*23) & 0xff)
						row[x*2+1] = byte((x*37 + y*41) & 0xff)
					}
					rows[y] = row
				}
				return rows
			},
		},
		{
			name: "gray_alpha16", w: 19, h: 17, colorType: 4, bitDepth: 16,
			rawRows: func(w, h int) [][]byte {
				rows := make([][]byte, h)
				for y := range h {
					row := make([]byte, w*4)
					for x := range w {
						g := uint16((x*257 + y*521) & 0xffff)
						a := uint16((x*1009 + y*313) & 0xffff)
						binary.BigEndian.PutUint16(row[x*4:x*4+2], g)
						binary.BigEndian.PutUint16(row[x*4+2:x*4+4], a)
					}
					rows[y] = row
				}
				return rows
			},
		},
	}
	for _, tc := range rawCases {
		t.Run(tc.name+"_"+dimLabel(tc.w, tc.h), func(t *testing.T) {
			data := buildRawPNG(t, tc.w, tc.h, tc.colorType, tc.bitDepth, tc.trns, tc.rawRows(tc.w, tc.h))
			assertReaderMatchesDecode(t, p, data)
		})
	}
}

func assertReaderMatchesDecode(t *testing.T, p *ImageProvider, data []byte) {
	t.Helper()
	got, err := p.PixelFingerprintReader(context.Background(), bytes.NewReader(data))
	if err != nil {
		t.Fatalf("PixelFingerprintReader: %v", err)
	}
	decoded, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("png.Decode: %v", err)
	}
	want := PixelFingerprint(decoded)
	if len(got) != len(want) {
		t.Fatalf("len(got) = %d, len(want) = %d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("fingerprint mismatch at index %d: reader=%v decode=%v", i, got[i], want[i])
		}
	}
}

func dimLabel(w, h int) string {
	return string([]byte{
		byte('0' + w/10), byte('0' + w%10), 'x',
		byte('0' + h/10), byte('0' + h%10),
	})
}

func patternGray8(w, h int) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetGray(x, y, color.Gray{Y: uint8((x*23 + y*41) & 0xff)})
		}
	}
	return img
}

func patternGray16(w, h int) *image.Gray16 {
	img := image.NewGray16(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetGray16(x, y, color.Gray16{Y: uint16((x*1031 + y*2053) & 0xffff)})
		}
	}
	return img
}

func patternRGBA8(w, h int, opaque bool) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			a := uint8(255)
			if !opaque {
				a = uint8((x*17 + y*29) & 0xff)
			}
			img.SetRGBA(x, y, color.RGBA{
				R: uint8((x*13 + y*7) & 0xff),
				G: uint8((x*31 + y*19) & 0xff),
				B: uint8((x*47 + y*53) & 0xff),
				A: a,
			})
		}
	}
	return img
}

func patternNRGBA8(w, h int) *image.NRGBA {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetNRGBA(x, y, color.NRGBA{
				R: uint8((x*13 + y*7) & 0xff),
				G: uint8((x*31 + y*19) & 0xff),
				B: uint8((x*47 + y*53) & 0xff),
				A: uint8((x*17 + y*29 + 1) & 0xff),
			})
		}
	}
	return img
}

func patternRGBA16(w, h int, opaque bool) *image.RGBA64 {
	img := image.NewRGBA64(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			a := uint16(0xffff)
			if !opaque {
				a = uint16((x*701 + y*907) & 0xffff)
			}
			img.SetRGBA64(x, y, color.RGBA64{
				R: uint16((x*503 + y*307) & 0xffff),
				G: uint16((x*809 + y*401) & 0xffff),
				B: uint16((x*1009 + y*601) & 0xffff),
				A: a,
			})
		}
	}
	return img
}

func patternNRGBA16(w, h int) *image.NRGBA64 {
	img := image.NewNRGBA64(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetNRGBA64(x, y, color.NRGBA64{
				R: uint16((x*503 + y*307) & 0xffff),
				G: uint16((x*809 + y*401) & 0xffff),
				B: uint16((x*1009 + y*601) & 0xffff),
				A: uint16((x*701 + y*907 + 1) & 0xffff),
			})
		}
	}
	return img
}

func patternPaletted(w, h, n int, withAlpha bool) *image.Paletted {
	pal := make(color.Palette, n)
	for i := range n {
		a := uint8(255)
		if withAlpha && i%3 == 0 {
			a = uint8((i * 37) & 0xff)
		}
		pal[i] = color.NRGBA{
			R: uint8((i * 73) & 0xff),
			G: uint8((i * 151) & 0xff),
			B: uint8((i * 211) & 0xff),
			A: a,
		}
	}
	img := image.NewPaletted(image.Rect(0, 0, w, h), pal)
	for y := range h {
		for x := range w {
			img.SetColorIndex(x, y, uint8((x*7+y*13)%n))
		}
	}
	return img
}

func packSubByteRows(w, h, bitDepth int, sample func(x, y int) byte) [][]byte {
	rowBytes := (w*bitDepth + 7) / 8
	rows := make([][]byte, h)
	mask := byte((1 << bitDepth) - 1)
	for y := range h {
		row := make([]byte, rowBytes)
		for x := range w {
			bitOffset := x * bitDepth
			shift := 8 - bitDepth - bitOffset%8
			row[bitOffset/8] |= (sample(x, y) & mask) << shift
		}
		rows[y] = row
	}
	return rows
}

func buildRawPNG(t *testing.T, w, h int, colorType byte, bitDepth int, trns []byte, rows [][]byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	buf.Write(pngSignature)

	var ihdr [13]byte
	binary.BigEndian.PutUint32(ihdr[0:4], uint32(w))
	binary.BigEndian.PutUint32(ihdr[4:8], uint32(h))
	ihdr[8] = byte(bitDepth)
	ihdr[9] = colorType
	writePNGChunk(&buf, "IHDR", ihdr[:])

	if len(trns) > 0 {
		writePNGChunk(&buf, "tRNS", trns)
	}

	var idat bytes.Buffer
	zw := zlib.NewWriter(&idat)
	for _, row := range rows {
		if _, err := zw.Write([]byte{0}); err != nil {
			t.Fatalf("zlib write filter: %v", err)
		}
		if _, err := zw.Write(row); err != nil {
			t.Fatalf("zlib write row: %v", err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zlib close: %v", err)
	}
	writePNGChunk(&buf, "IDAT", idat.Bytes())
	writePNGChunk(&buf, "IEND", nil)
	return buf.Bytes()
}

func writePNGChunk(buf *bytes.Buffer, chunkType string, data []byte) {
	var lenBuf [4]byte
	binary.BigEndian.PutUint32(lenBuf[:], uint32(len(data)))
	buf.Write(lenBuf[:])
	buf.WriteString(chunkType)
	buf.Write(data)
	crc := crc32.NewIEEE()
	_, _ = crc.Write([]byte(chunkType))
	_, _ = crc.Write(data)
	var crcBuf [4]byte
	binary.BigEndian.PutUint32(crcBuf[:], crc.Sum32())
	buf.Write(crcBuf[:])
}
