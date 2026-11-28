// OpenStaPLE reference-data file format ("OSPREF", version 1) -- header-only reader/writer helpers.
// Full description: tests/reference/README.md.
//
// File = 128-byte header | meta_len bytes of JSON metadata (UTF-8, not NUL terminated) | payload.
// Payload = nfields consecutive fields; each field = nsites records of payload_doubles doubles (little endian).
// Site order: global lattice, PHYSICAL coordinates, lexicographic with x fastest:
//     lex(x,y,z,t) = x + nx*(y + ny*(z + nz*t))
//   parity == OSPREF_PAR_ALL : record r is site lex = r            (nsites = V)
//   parity == OSPREF_PAR_EVEN/ODD: only the sites with (x+y+z+t)%2 == parity, record r is the site with
//                                  lex/2 == r (nx is even, so lex/2 is the usual checkerboard index), nsites = V/2.
// Record layout per kind:
//   OSPREF_KIND_LINK  : [mu][row][col] complex (re,im)  mu = 0..3 = x,y,z,t  -> 4*3*3*2 = 72 doubles
//   OSPREF_KIND_VEC   : [colour] complex (re,im)                            ->       3*2 =  6 doubles
//   OSPREF_KIND_LREAL : [mu] real (one number per link, e.g. the phase angle) ->          4 doubles
#ifndef OSP_REF_FORMAT_H
#define OSP_REF_FORMAT_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define OSPREF_MAGIC "OSPREF1"
#define OSPREF_VERSION 1
#define OSPREF_KIND_LINK 1
#define OSPREF_KIND_VEC 2
#define OSPREF_KIND_LREAL 3
#define OSPREF_PAR_EVEN 0
#define OSPREF_PAR_ODD 1
#define OSPREF_PAR_ALL 2

typedef struct {
	char magic[8];            // "OSPREF1\0"
	int32_t version;          // 1
	int32_t kind;             // OSPREF_KIND_*
	int32_t dims[4];          // nx, ny, nz, nt (physical)
	int32_t parity;           // OSPREF_PAR_*
	int32_t nfields;          // number of fields stored one after the other
	int64_t nsites;           // records per field (V or V/2)
	int64_t meta_len;         // bytes of JSON metadata after the header
	int64_t payload_doubles;  // doubles per record (72, 6 or 4)
	char reserved[64];        // zero
} ospref_header;              // 128 bytes

static inline int64_t ospref_payload_doubles(int kind)
{
	return kind == OSPREF_KIND_LINK ? 72 : kind == OSPREF_KIND_VEC ? 6 : kind == OSPREF_KIND_LREAL ? 4 : 0;
}

static inline int64_t ospref_lex(const int32_t dims[4], int x, int y, int z, int t)
{
	return (int64_t) x + dims[0] * ((int64_t) y + dims[1] * ((int64_t) z + (int64_t) dims[2] * t));
}

// Offset (in doubles) of record of site (x,y,z,t) in field f, or -1 if the site is not stored (other parity).
static inline int64_t ospref_offset(const ospref_header *h, int f, int x, int y, int z, int t)
{
	int64_t lex = ospref_lex(h->dims, x, y, z, t);
	int64_t r = lex;
	if(h->parity != OSPREF_PAR_ALL){
		if(((x + y + z + t) & 1) != h->parity) return -1;
		r = lex / 2;
	}
	return ((int64_t) f * h->nsites + r) * h->payload_doubles;
}

// Reads a whole file. On success returns 0 and sets *data (nfields*nsites*payload_doubles doubles, malloc'd)
// and *meta (NUL-terminated JSON, malloc'd). The caller frees both.
static inline int ospref_read(const char *path, ospref_header *h, double **data, char **meta)
{
	FILE *fp = fopen(path, "rb");
	if(!fp) return 1;
	if(fread(h, sizeof(*h), 1, fp) != 1 || strncmp(h->magic, OSPREF_MAGIC, 7) || h->version != OSPREF_VERSION){
		fclose(fp);
		return 2;
	}
	*meta = (char *) malloc(h->meta_len + 1);
	if(fread(*meta, 1, h->meta_len, fp) != (size_t) h->meta_len){ fclose(fp); return 3; }
	(*meta)[h->meta_len] = 0;
	size_t n = (size_t) h->nfields * h->nsites * h->payload_doubles;
	*data = (double *) malloc(n * sizeof(double));
	if(fread(*data, sizeof(double), n, fp) != n){ fclose(fp); return 4; }
	fclose(fp);
	return 0;
}

static inline int ospref_write(const char *path, int kind, const int32_t dims[4], int parity, int nfields,
                               const char *meta, const double *data)
{
	ospref_header h;
	memset(&h, 0, sizeof(h));
	memcpy(h.magic, OSPREF_MAGIC, 8);
	h.version = OSPREF_VERSION;
	h.kind = kind;
	memcpy(h.dims, dims, 4 * sizeof(int32_t));
	h.parity = parity;
	h.nfields = nfields;
	int64_t vol = (int64_t) dims[0] * dims[1] * dims[2] * dims[3];
	h.nsites = parity == OSPREF_PAR_ALL ? vol : vol / 2;
	h.meta_len = (int64_t) strlen(meta);
	h.payload_doubles = ospref_payload_doubles(kind);
	FILE *fp = fopen(path, "wb");
	if(!fp) return 1;
	size_t n = (size_t) nfields * h.nsites * h.payload_doubles;
	int err = fwrite(&h, sizeof(h), 1, fp) != 1 || fwrite(meta, 1, h.meta_len, fp) != (size_t) h.meta_len ||
	          fwrite(data, sizeof(double), n, fp) != n;
	return fclose(fp) || err;
}

// Deterministic Gaussian source used for every seeded field (see README.md, "Seeded fields"):
// complex value of colour c at global physical site lex, for (seed, stream); Re, Im ~ N(0, 1/2).
static inline uint64_t ospref_splitmix64(uint64_t z)
{
	z += 0x9E3779B97F4A7C15ULL;
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}
static inline void ospref_gauss(uint64_t seed, uint64_t stream, int64_t lex, int c, double *re, double *im)
{
	const uint64_t base = seed * 0x9E3779B97F4A7C15ULL + stream * 0xBF58476D1CE4E5B9ULL;
	const uint64_t i = 2 * (3 * (uint64_t) lex + (uint64_t) c);
	const double u0 = (double) ((ospref_splitmix64(base + i) >> 11) + 1) * 0x1.0p-53;      // (0,1]
	const double u1 = (double) ((ospref_splitmix64(base + i + 1) >> 11) + 1) * 0x1.0p-53;
	const double r = sqrt(-log(u0));
	*re = r * cos(6.283185307179586 * u1);
	*im = r * sin(6.283185307179586 * u1);
}

#endif
