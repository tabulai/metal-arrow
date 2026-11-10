#ifndef MA_POLICY_H
#define MA_POLICY_H

typedef enum ma_compare_op {
    MA_COMPARE_EQ = 0, MA_COMPARE_NE = 1, MA_COMPARE_LT = 2,
    MA_COMPARE_LE = 3, MA_COMPARE_GT = 4, MA_COMPARE_GE = 5
} ma_compare_op;

typedef enum ma_overflow_mode {
    MA_OVERFLOW_CHECKED = 0, MA_OVERFLOW_WRAP = 1
} ma_overflow_mode;

typedef enum ma_null_keys {
    MA_NULL_KEYS_MATCH = 0, MA_NULL_KEYS_NEVER = 1
} ma_null_keys;

#endif
