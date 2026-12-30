// Count exact centred 31- and 51-mer occurrences on the primary chromosomes.
// Each readout is keyed by the complete 62-bit encoding (no fingerprint matches).
#include <cstdint>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
using namespace std;
struct Query {
    string bases;
    uint64_t n31 = 0, n51 = 0;
};
const uint64_t mask = (uint64_t(1)<<62)-1;
static unsigned char code[256];

uint64_t central(const string &s){
    uint64_t v=0;
    for(int i=10;i<41;i++) v=(v<<2)|code[(unsigned char)s[i]];
    return v;
}

int main(int argc,char**argv){
    if(argc!=2) return 2;
    ifstream fa(argv[1]);
    if(!fa) return 3;
    fill(begin(code),end(code),4);
    for(int i=0;i<4;i++) code[(unsigned char)"ACGT"[i]]=i;
    unordered_set<string> pri={"chrX","chrY","chrM"};
    for(int i=1;i<=22;i++) pri.insert("chr"+to_string(i));
    unordered_map<uint64_t,vector<int>> lookup;
    vector<Query> q;
    vector<unsigned char> possible(1<<24);
    string s;
    while(cin>>s){
        if(s.size()!=51||s.find_first_not_of("ACGT")!=string::npos) return 4;
        for(int strand=0;strand<2;strand++){
            if(strand){
                reverse(s.begin(),s.end());
                for(char &c:s)c="TGCA"[code[(unsigned char)c]];
            }
            auto key = central(s);
            lookup[key].push_back(q.size());
            possible[(key^(key>>24)^(key>>48))&0xffffff]=1;
            q.push_back({s,0,0});
        }
    }
    auto visit = [&] (const string &chromosome) {
        uint64_t v=0;
        size_t run=0;
        for(size_t i=0;i<chromosome.size();++i){
            unsigned b=code[(unsigned char)chromosome[i]];
            if(b>=4) {run=0;v=0;continue;}
            v=((v<<2)|b)&mask;
            if(++run<31 || !possible[(v^(v>>24)^(v>>48))&0xffffff])continue;
            const auto it=lookup.find(v);
            if(it==lookup.end())continue;
            for(int k:it->second){
                ++q[k].n31;
                if(i>=40 && i+10<chromosome.size() &&
                   chromosome.compare(i-40,51,q[k].bases)==0) ++q[k].n51;
            }
        }
    };
    bool take=false;
    string chrom;
    string line;
    while(getline(fa,line)){
        if(line.empty())continue;
        if(line[0]=='>'){
            if(take) visit(chrom);
            chrom.clear();
            string name=line.substr(1);
            name=name.substr(0,name.find_first_of(" \t\r"));
            take=pri.count(name);
        } else if(take) {
            if(line.back()=='\r')line.pop_back();
            for(char &c:line)c=char(toupper((unsigned char)c));
            chrom+=line;
        }
    }
    if(take) visit(chrom);
    for(size_t i=0;i<q.size();i+=2)
        cout <<q[i].n31+q[i+1].n31<<'\t'<<q[i].n51+q[i+1].n51<<'\n';
    return 0;
}
