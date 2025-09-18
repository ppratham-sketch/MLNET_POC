using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Web;

namespace MLNet_POC.LLM
{
    public class MatchTextInput
    {
        public List<string> MainList { get; set; }
        public List<string> ReferenceList { get; set; }
    }

}